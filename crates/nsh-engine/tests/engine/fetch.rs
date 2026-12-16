//! `fetch` through the engine: requests reach the platform network on its
//! own threads, responses come back to JS, aborted requests are cancelled.

use std::{
    sync::{Arc, Mutex, mpsc},
    time::Duration,
};

use nsh_core::{ApproxTextEngine, MountBatch, MountItem, Size, geometry::px};
use nsh_engine::{
    App, Bundle, Engine, EngineConfig, FetchEvent, FetchEvents, FetchTask, HostChannel, HttpBody,
    HttpHead, HttpRequest, MountSink, Network, PluginConfig, Policy,
};

struct Sink(mpsc::Sender<MountBatch>);

impl MountSink for Sink {
    fn submit(&self, batch: MountBatch) {
        let _ = self.0.send(batch);
    }
}

/// A task that only records its cancellation.
struct Task(Option<Box<dyn FnOnce() + Send>>);

impl FetchTask for Task {
    fn send(&mut self, _: Vec<u8>) {}
    fn finish(&mut self) {}
    fn pause(&mut self, _: bool) {}
    fn cancel(mut self: Box<Self>) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

/// Answers `response` with `body` in two chunks, on another thread.
fn answer(mut events: FetchEvents, head: HttpHead, body: Vec<u8>) {
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(5));
        events(FetchEvent::Head(head));
        let (a, b) = body.split_at(body.len() / 2);
        events(FetchEvent::Data(a.to_vec()));
        events(FetchEvent::Data(b.to_vec()));
        events(FetchEvent::End);
    });
}

/// Answers on a background thread, echoing the request.
#[derive(Default)]
struct EchoNetwork {
    cancelled: Arc<Mutex<Vec<String>>>,
    /// Whether each request let the platform follow its redirects.
    follows: Arc<Mutex<Vec<bool>>>,
}

impl Network for EchoNetwork {
    fn fetch(&self, request: HttpRequest, events: FetchEvents) -> Box<dyn FetchTask> {
        self.follows.lock().unwrap().push(request.follow_redirects);
        let url = request.url.clone();
        if url.ends_with("/slow") {
            let cancelled = self.cancelled.clone();
            return Box::new(Task(Some(Box::new(move || {
                cancelled.lock().unwrap().push(url)
            }))));
        }
        let sent = match &request.body {
            HttpBody::Bytes(b) => String::from_utf8_lossy(b).into_owned(),
            _ => String::new(),
        };
        let body = format!("{} {} {sent}", request.method, request.url);
        let head = HttpHead {
            status: 200,
            url: request.url,
            headers: vec![("content-type".into(), "text/plain".into())],
            ..HttpHead::default()
        };
        answer(events, head, body.into_bytes());
        Box::new(Task(None))
    }
}

const APP: &str = r#"
import { mount, signal, Text } from "nsh";
const text = signal("loading");
const slow = new AbortController();
fetch("https://example.com/slow", { signal: slow.signal }).catch((e) => console.log(e.name));
fetch("https://example.com/echo", { method: "PUT", body: "hi" })
  .then((r) => r.text())
  .then((t) => { text.set(t); slow.abort(); });
mount(() => <Text>{text()}</Text>);
"#;

fn texts(batch: &MountBatch) -> Vec<String> {
    batch
        .items
        .iter()
        .filter_map(|i| match i {
            MountItem::Text { text, .. } => Some(text.text.to_string()),
            _ => None,
        })
        .collect()
}

#[test]
fn fetch_round_trips_through_the_platform_network() {
    let dir = std::env::temp_dir().join(format!("nsh-fetch-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let entry = dir.join("App.tsx");
    std::fs::write(&entry, APP).unwrap();
    let bundle = nsh_bundler::bundle(&nsh_bundler::BundleOptions {
        entry,
        minify: false,
        split: false,
        ui_sets: vec![nsh_base::registry().into()],
        ..Default::default()
    })
    .unwrap();
    let network = Arc::new(EchoNetwork::default());
    let cancelled = network.cancelled.clone();
    let (tx, rx) = mpsc::channel();
    let config = EngineConfig {
        // SAFETY: compiled just now by this runtime.
        app: nsh_engine::App::Js(unsafe {
            Bundle::bytecode(nsh_js::compile_bytecode(&bundle.code, false).unwrap())
        }),
        viewport: Size::new(px(320.0), px(480.0)),
        trace: false,
        content_culling: false,
        network: Some(network),
        websocket: None,
        refuse_connections: None,
        filesystem: None,
        assets: None,
        environment: Default::default(),
        header_heights: (nsh_core::Points(44.0), nsh_core::Points(96.0)),
        limits: nsh_engine::Limits::default(),
        ui_sets: Vec::new(),
        runtime: None,
        support_dir: None,
        cache: nsh_engine::CacheOptions::off(),
        storage: None,
        clock: Default::default(),
        context: Default::default(),
        pinned: Default::default(),
        clipboard: None,
        host: Default::default(),
        picker: None,
        audio: None,
        windows: None,
        login_item: None,
        data_dir: None,
    };
    let _engine = Engine::start(config, || ApproxTextEngine, Sink(tx)).unwrap();
    assert_eq!(
        texts(&rx.recv_timeout(Duration::from_secs(5)).unwrap()),
        ["loading"]
    );
    assert_eq!(
        texts(&rx.recv_timeout(Duration::from_secs(5)).unwrap()),
        ["PUT https://example.com/echo hi"]
    );
    // The abort reaches the network once the engine pumps it.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while cancelled.lock().unwrap().is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "slow request not cancelled"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(*cancelled.lock().unwrap(), ["https://example.com/slow"]);
}

#[test]
fn plugin_fetch_responses_return_to_the_requesting_vm() {
    fn bundle(name: &str) -> Bundle {
        let source = format!(
            r#"import {{ host }} from "nsh";
fetch("https://example.com/{name}").then(r => r.text())
  .then(text => host.post("probe", text));"#
        );
        let code = nsh_bundler::compile_module("App.tsx", &source, &[]).unwrap();
        let mut capabilities = nsh_core::access::Capabilities::all();
        capabilities.host = vec!["probe".into()];
        let mut policy = Policy::default();
        policy.declared = Some(capabilities);
        Bundle::source(code).with_policy(policy)
    }
    let (tx, rx) = mpsc::channel();
    let channel = |name: &'static str| {
        let host = HostChannel::new();
        let tx = tx.clone();
        host.handle("probe", move |call| {
            tx.send((name, call.data().as_str().unwrap().to_owned()))
                .unwrap();
        });
        host
    };
    let mut config = EngineConfig::new(App::Js(bundle("shell")));
    config.network = Some(Arc::new(EchoNetwork::default()));
    config.host = channel("shell");
    let (mounts, _) = mpsc::channel();
    let engine = Engine::start(config, || ApproxTextEngine, Sink(mounts)).unwrap();
    for name in ["one", "two"] {
        engine
            .control()
            .load_plugin(PluginConfig::new(name, bundle(name)).with_host(channel(name)));
    }
    let mut responses = Vec::new();
    for _ in 0..3 {
        let response = rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or_else(|err| panic!("fetch response: {err}, received {responses:?}"));
        responses.push(response);
    }
    responses.sort();
    assert_eq!(
        responses,
        [
            ("one", "GET https://example.com/one ".into()),
            ("shell", "GET https://example.com/shell ".into()),
            ("two", "GET https://example.com/two ".into()),
        ]
    );
}

#[test]
fn plugin_fetch_without_network_rejects() {
    let code = nsh_bundler::compile_module(
        "App.tsx",
        r#"
import { host } from "nsh";
fetch("https://example.com/").then(
  () => host.post("probe", "unexpected success"),
  error => host.post("probe", error.message),
);
"#,
        &[],
    )
    .unwrap();
    let mut capabilities = nsh_core::access::Capabilities::all();
    capabilities.host = vec!["probe".into()];
    let mut policy = Policy::default();
    policy.declared = Some(capabilities);
    let (tx, rx) = mpsc::channel();
    let host = HostChannel::new();
    host.handle("probe", move |call| tx.send(call.data().clone()).unwrap());
    let config = EngineConfig::new(App::Js(Bundle::source(String::new())));
    let (mounts, _) = mpsc::channel();
    let engine = Engine::start(config, || ApproxTextEngine, Sink(mounts)).unwrap();
    engine.control().load_plugin(
        PluginConfig::new("plugin", Bundle::source(code).with_policy(policy)).with_host(host),
    );
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        "Network request failed: this host has no network stack"
    );
}

#[test]
fn plugin_fetch_cannot_read_the_shells_bundled_assets() {
    struct ShellAssets;
    impl nsh_engine::Assets for ShellAssets {
        fn read(&self, _: &str) -> Result<Vec<u8>, String> {
            Ok(b"shell-only".to_vec())
        }
    }
    let code = nsh_bundler::compile_module(
        "App.tsx",
        r#"
import { host } from "nsh";
fetch("asset:/shell-secret").then(r => r.text())
  .then(text => host.post("probe", text), () => host.post("probe", "refused"));
"#,
        &[],
    )
    .unwrap();
    let mut capabilities = nsh_core::access::Capabilities::all();
    capabilities.host = vec!["probe".into()];
    let mut policy = Policy::default();
    policy.declared = Some(capabilities);
    let (tx, rx) = mpsc::channel();
    let host = HostChannel::new();
    host.handle("probe", move |call| tx.send(call.data().clone()).unwrap());
    let mut config = EngineConfig::new(App::Js(Bundle::source(String::new())));
    config.assets = Some(Arc::new(ShellAssets));
    let (mounts, _) = mpsc::channel();
    let engine = Engine::start(config, || ApproxTextEngine, Sink(mounts)).unwrap();
    engine.control().load_plugin(
        PluginConfig::new("plugin", Bundle::source(code).with_policy(policy)).with_host(host),
    );
    assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), "refused");
}

#[test]
fn plugin_fetch_is_cancelled_when_the_plugin_is_replaced() {
    struct HeldNetwork {
        started: mpsc::Sender<(String, FetchEvents)>,
        cancelled: mpsc::Sender<String>,
    }
    impl Network for HeldNetwork {
        fn fetch(&self, request: HttpRequest, events: FetchEvents) -> Box<dyn FetchTask> {
            self.started.send((request.url.clone(), events)).unwrap();
            let cancelled = self.cancelled.clone();
            Box::new(Task(Some(Box::new(move || {
                cancelled.send(request.url).unwrap();
            }))))
        }
    }
    let (started_tx, started_rx) = mpsc::channel();
    let (cancel_tx, cancel_rx) = mpsc::channel();
    let mut config = EngineConfig::new(App::Js(Bundle::source(String::new())));
    config.network = Some(Arc::new(HeldNetwork {
        started: started_tx,
        cancelled: cancel_tx,
    }));
    let (mounts, _) = mpsc::channel();
    let engine = Engine::start(config, || ApproxTextEngine, Sink(mounts)).unwrap();
    let (posts_tx, posts_rx) = mpsc::channel();
    let load = |name: &str| {
        let code = nsh_bundler::compile_module(
            "App.tsx",
            &format!(
                r#"
import {{ host }} from "nsh";
fetch("https://example.com/{name}").then(r => r.text()).then(t => host.post("probe", t));
"#
            ),
            &[],
        )
        .unwrap();
        let host = HostChannel::new();
        let tx = posts_tx.clone();
        host.handle("probe", move |call| tx.send(call.data().clone()).unwrap());
        let mut capabilities = nsh_core::access::Capabilities::all();
        capabilities.host = vec!["probe".into()];
        let mut policy = Policy::default();
        policy.declared = Some(capabilities);
        engine.control().load_plugin(
            PluginConfig::new("plugin", Bundle::source(code).with_policy(policy)).with_host(host),
        );
    };
    load("old");
    let (old_url, mut old_events) = started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    load("new");
    let (new_url, mut new_events) = started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(
        cancel_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("old request cancelled"),
        old_url
    );
    for (events, url, text) in [
        (&mut old_events, old_url, "stale"),
        (&mut new_events, new_url, "fresh"),
    ] {
        events(FetchEvent::Head(HttpHead {
            status: 200,
            url,
            ..HttpHead::default()
        }));
        events(FetchEvent::Data(text.as_bytes().to_vec()));
        events(FetchEvent::End);
    }
    assert_eq!(
        posts_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        "fresh"
    );
    assert!(posts_rx.try_recv().is_err());
}

fn settle_startup(engine: &Engine) {
    let (tx, rx) = mpsc::channel();
    engine.control().flush(move |_| tx.send(()).unwrap());
    rx.recv_timeout(Duration::from_secs(5)).unwrap();
}

fn restricted_plugin(source: &str, host: HostChannel) -> PluginConfig {
    let code = nsh_bundler::compile_module("App.tsx", source, &[]).unwrap();
    let mut capabilities = nsh_core::access::Capabilities::from_json(&serde_json::json!({
        "network": { "hosts": ["api.example.com"] }
    }))
    .unwrap();
    capabilities.host = vec!["probe".into()];
    let policy = Policy {
        declared: Some(capabilities),
        ..Policy::default()
    };
    PluginConfig::new("restricted", Bundle::source(code).with_policy(policy)).with_host(host)
}

#[test]
fn plugin_fetch_from_refusal_catch_starts_without_an_external_wake() {
    let (tx, rx) = mpsc::channel();
    let host = HostChannel::new();
    host.handle("probe", move |call| tx.send(call.data().clone()).unwrap());
    let mut config = EngineConfig::new(App::Js(Bundle::source(String::new())));
    config.network = Some(Arc::new(EchoNetwork::default()));
    let (mounts, _) = mpsc::channel();
    let engine = Engine::start(config, || ApproxTextEngine, Sink(mounts)).unwrap();
    settle_startup(&engine);
    engine.control().load_plugin(restricted_plugin(
        r#"import { host } from "nsh";
fetch("https://evil.io/").catch(() => fetch("https://api.example.com/retry"))
  .then(r => r.text()).then(text => host.post("probe", text));"#,
        host,
    ));
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(2)).expect("retry hung"),
        "GET https://api.example.com/retry "
    );
}

#[test]
fn shell_refusal_reactions_commit_and_start_the_next_request() {
    let source = r#"import { host } from "nsh";
fetch("https://evil.io/").catch(() => {
  host.post("probe", "refused");
  return fetch("https://api.example.com/retry");
}).then(r => r.text()).then(text => host.post("probe", text));"#;
    let code = nsh_bundler::compile_module("App.tsx", source, &[]).unwrap();
    let mut capabilities = nsh_core::access::Capabilities::from_json(&serde_json::json!({
        "network": { "hosts": ["api.example.com"] }
    }))
    .unwrap();
    capabilities.host = vec!["probe".into()];
    let policy = Policy {
        declared: Some(capabilities),
        ..Policy::default()
    };
    let (tx, rx) = mpsc::channel();
    let host = HostChannel::new();
    host.handle("probe", move |call| tx.send(call.data().clone()).unwrap());
    let mut config = EngineConfig::new(App::Js(Bundle::source(code).with_policy(policy)));
    config.network = Some(Arc::new(EchoNetwork::default()));
    config.host = host;
    let (mounts, _) = mpsc::channel();
    let _engine = Engine::start(config, || ApproxTextEngine, Sink(mounts)).unwrap();
    assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), "refused");
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(2)).unwrap(),
        "GET https://api.example.com/retry "
    );
}

#[test]
fn local_engine_drains_refusal_reactions_in_its_pump() {
    struct Immediate;
    impl Network for Immediate {
        fn fetch(&self, request: HttpRequest, mut events: FetchEvents) -> Box<dyn FetchTask> {
            events(FetchEvent::Head(HttpHead {
                status: 200,
                url: request.url,
                ..HttpHead::default()
            }));
            events(FetchEvent::Data(b"ok".to_vec()));
            events(FetchEvent::End);
            Box::new(Task(None))
        }
    }
    let source = r#"import { host } from "nsh";
fetch("https://evil.io/").catch(() => fetch("https://api.example.com/retry"))
  .then(r => r.text()).then(text => host.post("probe", text));"#;
    let code = nsh_bundler::compile_module("App.tsx", source, &[]).unwrap();
    let mut capabilities = nsh_core::access::Capabilities::from_json(&serde_json::json!({
        "network": { "hosts": ["api.example.com"] }
    }))
    .unwrap();
    capabilities.host = vec!["probe".into()];
    let policy = Policy {
        declared: Some(capabilities),
        ..Policy::default()
    };
    let (tx, rx) = mpsc::channel();
    let host = HostChannel::new();
    host.handle("probe", move |call| tx.send(call.data().clone()).unwrap());
    let mut config = EngineConfig::new(App::Js(Bundle::source(code).with_policy(policy)));
    config.network = Some(Arc::new(Immediate));
    config.host = host;
    let (mounts, _) = mpsc::channel();
    let mut engine =
        nsh_engine::LocalEngine::start(config, ApproxTextEngine, Sink(mounts)).unwrap();
    engine.pump();
    assert_eq!(rx.try_recv().expect("retry was not drained"), "ok");
}

#[test]
fn plugin_asset_refusal_catch_starts_an_allowed_request() {
    let (tx, rx) = mpsc::channel();
    let host = HostChannel::new();
    host.handle("probe", move |call| tx.send(call.data().clone()).unwrap());
    let mut config = EngineConfig::new(App::Js(Bundle::source(String::new())));
    config.network = Some(Arc::new(EchoNetwork::default()));
    let (mounts, _) = mpsc::channel();
    let engine = Engine::start(config, || ApproxTextEngine, Sink(mounts)).unwrap();
    settle_startup(&engine);
    engine.control().load_plugin(restricted_plugin(
        r#"import { host } from "nsh";
fetch("asset:/secret").catch(() => fetch("https://api.example.com/retry"))
  .then(r => r.text()).then(text => host.post("probe", text));"#,
        host,
    ));
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(2)).unwrap(),
        "GET https://api.example.com/retry "
    );
}

#[test]
fn plugin_refusal_catch_can_cancel_a_request_in_the_same_batch() {
    /// Never answers; tells which requests are cancelled.
    struct Pending(Mutex<mpsc::Sender<String>>);
    impl Network for Pending {
        fn fetch(&self, request: HttpRequest, _: FetchEvents) -> Box<dyn FetchTask> {
            let cancelled = self.0.lock().unwrap().clone();
            Box::new(Task(Some(Box::new(move || {
                let _ = cancelled.send(request.url);
            }))))
        }
    }
    let (tx, rx) = mpsc::channel();
    let host = HostChannel::new();
    host.handle("probe", move |call| tx.send(call.data().clone()).unwrap());
    let (cancel_tx, cancelled) = mpsc::channel();
    let mut config = EngineConfig::new(App::Js(Bundle::source(String::new())));
    config.network = Some(Arc::new(Pending(Mutex::new(cancel_tx))));
    let (mounts, _) = mpsc::channel();
    let engine = Engine::start(config, || ApproxTextEngine, Sink(mounts)).unwrap();
    settle_startup(&engine);
    engine.control().load_plugin(restricted_plugin(
        r#"import { host } from "nsh";
const controller = new AbortController();
fetch("https://evil.io/").catch(() => controller.abort());
fetch("https://api.example.com/cancelled", { signal: controller.signal })
  .catch(e => host.post("probe", e.name));"#,
        host,
    ));
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(2)).unwrap(),
        "AbortError"
    );
    assert_eq!(
        cancelled.recv_timeout(Duration::from_secs(2)).unwrap(),
        "https://api.example.com/cancelled"
    );
}

#[test]
fn slow_platform_start_is_not_charged_as_plugin_cpu() {
    struct SlowStart {
        started: mpsc::Sender<()>,
        cancelled: mpsc::Sender<()>,
    }
    impl Network for SlowStart {
        fn fetch(&self, _: HttpRequest, _: FetchEvents) -> Box<dyn FetchTask> {
            std::thread::sleep(Duration::from_millis(150));
            self.started.send(()).unwrap();
            let cancelled = self.cancelled.clone();
            Box::new(Task(Some(Box::new(move || {
                cancelled.send(()).unwrap();
            }))))
        }
    }
    struct Reports(mpsc::Sender<String>);
    impl MountSink for Reports {
        fn submit(&self, _: MountBatch) {}
        fn report_error(&self, message: &str) {
            self.0.send(message.to_owned()).unwrap();
        }
    }
    let (started_tx, started_rx) = mpsc::channel();
    let (cancel_tx, cancel_rx) = mpsc::channel();
    let (report_tx, report_rx) = mpsc::channel();
    let mut config = EngineConfig::new(App::Js(Bundle::source(String::new())));
    config.network = Some(Arc::new(SlowStart {
        started: started_tx,
        cancelled: cancel_tx,
    }));
    let engine = Engine::start(config, || ApproxTextEngine, Reports(report_tx)).unwrap();
    settle_startup(&engine);
    engine.control().load_plugin(
        restricted_plugin("fetch('https://api.example.com/held');", HostChannel::new())
            .with_cpu_window_budget(Some(Duration::from_millis(50))),
    );
    started_rx
        .recv_timeout(Duration::from_secs(2))
        .unwrap_or_else(|err| {
            panic!(
                "request not started: {err}; report: {:?}",
                report_rx.try_recv()
            )
        });
    settle_startup(&engine);
    assert!(
        report_rx.try_recv().is_err(),
        "platform time stopped plugin"
    );
    assert!(
        cancel_rx.try_recv().is_err(),
        "request cancelled prematurely"
    );
    engine.control().unload_plugin("restricted");
    cancel_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("request not cancelled on unload");
}

/// Redirects `/hop/<url>` to `<url>`; answers everything else.
struct RedirectNetwork {
    seen: Arc<Mutex<Vec<String>>>,
}

impl Network for RedirectNetwork {
    fn fetch(&self, request: HttpRequest, events: FetchEvents) -> Box<dyn FetchTask> {
        self.seen.lock().unwrap().push(request.url.clone());
        assert!(
            !request.follow_redirects,
            "the engine follows redirects itself"
        );
        let (head, body) = match request.url.split_once("/hop/") {
            Some((_, to)) => (
                HttpHead {
                    status: 302,
                    url: request.url.clone(),
                    headers: vec![("location".into(), to.into())],
                    ..HttpHead::default()
                },
                b"moved".to_vec(),
            ),
            None => (
                HttpHead {
                    status: 200,
                    url: request.url.clone(),
                    ..HttpHead::default()
                },
                b"ok".to_vec(),
            ),
        };
        answer(events, head, body);
        Box::new(Task(None))
    }
}

#[test]
fn plugin_fetch_enforces_its_own_capabilities_on_redirects() {
    let code = nsh_bundler::compile_module(
        "App.tsx",
        r#"
import { host } from "nsh";
const outcome = p => p.then(r => r.text(), e => `${e.name} ${e.code} ${e.resource}`);
Promise.all([
  outcome(fetch("https://evil.io/")),
  outcome(fetch("https://api.example.com/hop/https://evil.io/steal")),
  outcome(fetch("https://api.example.com/ok")),
]).then(results => host.post("probe", results));
"#,
        &[],
    )
    .unwrap();
    let mut capabilities = nsh_core::access::Capabilities::from_json(&serde_json::json!({
        "network": { "hosts": ["api.example.com"] }
    }))
    .unwrap();
    capabilities.host = vec!["probe".into()];
    let mut policy = Policy::default();
    policy.declared = Some(capabilities);
    let plugin = Bundle::source(code).with_policy(policy);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (tx, rx) = mpsc::channel();
    let host = HostChannel::new();
    host.handle("probe", move |call| tx.send(call.data().clone()).unwrap());
    let mut config = EngineConfig::new(App::Js(Bundle::source(String::new())));
    config.network = Some(Arc::new(RedirectNetwork { seen: seen.clone() }));
    let (mounts, _) = mpsc::channel();
    let engine = Engine::start(config, || ApproxTextEngine, Sink(mounts)).unwrap();
    engine
        .control()
        .load_plugin(PluginConfig::new("restricted", plugin).with_host(host));
    let result = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("plugin results");
    let results = result.as_array().unwrap();
    assert_eq!(results[0], "TypeError ERR_ACCESS_DENIED https://evil.io/");
    assert_eq!(
        results[1],
        "TypeError ERR_ACCESS_DENIED https://evil.io/steal"
    );
    assert_eq!(results[2], "ok");
    assert!(
        !seen
            .lock()
            .unwrap()
            .iter()
            .any(|url| url.starts_with("https://evil.io/"))
    );
}

const CHECKED_APP: &str = r#"
import { mount, registerFont, signal, Text } from "nsh";
const text = signal("loading");
const outcome = (p) => p.then(
  (r) => r.text().then((t) => `${t}${r.redirected ? " (redirected)" : ""}`),
  (e) => `${e.name} ${e.code} ${e.permission} ${e.resource}: ${e.message}`,
);
const font = (p) => p.then(
  ({ family }) => `registered ${family}`,
  (e) => `${e.name} ${e.code} ${e.permission} ${e.resource}`,
);
Promise.all([
  outcome(fetch("https://evil.io/")),
  outcome(fetch("https://api.example.com/hop/https://api.example.com/final")),
  outcome(fetch("https://api.example.com/hop/https://evil.io/steal")),
  font(registerFont("https://evil.io/font.woff2")),
  font(registerFont("https://api.example.com/hop/https://evil.io/font.woff2")),
]).then((r) => text.set(r.join(" | ")));
mount(() => <Text>{text()}</Text>);
"#;

#[test]
fn fetch_stays_within_the_capabilities() {
    let dir = std::env::temp_dir().join(format!("nsh-fetch-caps-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let entry = dir.join("App.tsx");
    std::fs::write(&entry, CHECKED_APP).unwrap();
    let bundle = nsh_bundler::bundle(&nsh_bundler::BundleOptions {
        entry,
        minify: false,
        split: false,
        ui_sets: vec![nsh_base::registry().into()],
        ..Default::default()
    })
    .unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (tx, rx) = mpsc::channel();
    let config = EngineConfig {
        // SAFETY: compiled just now by this runtime.
        app: nsh_engine::App::Js(
            unsafe { Bundle::bytecode(nsh_js::compile_bytecode(&bundle.code, false).unwrap()) }
                .with_capabilities_json(Some(r#"{ "network": { "hosts": ["api.example.com"] } }"#))
                .unwrap(),
        ),
        viewport: Size::new(px(320.0), px(480.0)),
        trace: false,
        content_culling: false,
        network: Some(Arc::new(RedirectNetwork { seen: seen.clone() })),
        websocket: None,
        refuse_connections: None,
        filesystem: None,
        assets: None,
        environment: Default::default(),
        header_heights: (nsh_core::Points(44.0), nsh_core::Points(96.0)),
        limits: nsh_engine::Limits::default(),
        ui_sets: Vec::new(),
        runtime: None,
        support_dir: None,
        cache: nsh_engine::CacheOptions::off(),
        storage: None,
        clock: Default::default(),
        context: Default::default(),
        pinned: Default::default(),
        clipboard: None,
        host: Default::default(),
        picker: None,
        audio: None,
        windows: None,
        login_item: None,
        data_dir: None,
    };
    let _engine = Engine::start(config, || ApproxTextEngine, Sink(tx)).unwrap();
    assert_eq!(
        texts(&rx.recv_timeout(Duration::from_secs(5)).unwrap()),
        ["loading"]
    );
    let result = texts(&rx.recv_timeout(Duration::from_secs(5)).unwrap()).join("");
    let parts: Vec<&str> = result.split(" | ").collect();
    // Refused requests and redirects reject as every failed fetch, with a
    // `TypeError`, and say what was refused.
    assert!(
        parts[0].starts_with("TypeError ERR_ACCESS_DENIED network https://evil.io/: ")
            && parts[0].contains("`evil.io` to capabilities.network"),
        "{result}"
    );
    assert_eq!(parts[1], "ok (redirected)");
    assert!(
        parts[2].starts_with("TypeError ERR_ACCESS_DENIED network https://evil.io/steal: ")
            && parts[2].contains("https://evil.io/steal is not granted"),
        "{result}"
    );
    // `registerFont` reads its URL as `fetch` does, and its refusals carry
    // the same fields, a redirect's too: an `Error`, as every module
    // function's refusal.
    assert_eq!(
        parts[3],
        "Error ERR_ACCESS_DENIED network https://evil.io/font.woff2"
    );
    assert_eq!(
        parts[4],
        "Error ERR_ACCESS_DENIED network https://evil.io/font.woff2"
    );
    // evil.io was never contacted.
    assert!(
        seen.lock()
            .unwrap()
            .iter()
            .all(|u| !u.starts_with("https://evil.io"))
    );
}

const PATH_APP: &str = r#"
import { mount, registerFont, signal, Text } from "nsh";
const text = signal("loading");
const outcome = (p) => p.then((r) => r.text(), (e) => `${e.code} ${e.resource}`);
const font = (p) => p.then(({ family }) => `registered ${family}`, (e) => `${e.code ?? e.name}`);
Promise.all([
  outcome(fetch("https://api.example.com/public/../private")),
  font(registerFont("https://api.example.com/public/../private.woff2")),
  font(registerFont("https://api.example.com/public/%2e%2e/private.woff2")),
  font(registerFont("https://api.example.com/private/../public/f.woff2")),
]).then((r) => text.set(r.join(" | ")));
mount(() => <Text>{text()}</Text>);
"#;

/// A path rule holds for every request, `registerFont`'s raw URL as much as
/// `fetch`'s parsed one: the path is matched as WHATWG's parser resolves it,
/// and the request goes out with that URL.
#[test]
fn path_rules_hold_for_every_request() {
    let dir = std::env::temp_dir().join(format!("nsh-fetch-paths-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let entry = dir.join("App.tsx");
    std::fs::write(&entry, PATH_APP).unwrap();
    let bundle = nsh_bundler::bundle(&nsh_bundler::BundleOptions {
        entry,
        minify: false,
        split: false,
        ui_sets: vec![nsh_base::registry().into()],
        ..Default::default()
    })
    .unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (tx, rx) = mpsc::channel();
    let config = EngineConfig {
        // SAFETY: compiled just now by this runtime.
        app: nsh_engine::App::Js(
            unsafe { Bundle::bytecode(nsh_js::compile_bytecode(&bundle.code, false).unwrap()) }
                .with_capabilities_json(Some(
                    r#"{ "network": { "http": [{ "host": "api.example.com", "pathPrefix": "/public" }] } }"#,
                ))
                .unwrap(),
        ),
        viewport: Size::new(px(320.0), px(480.0)),
        trace: false,
        content_culling: false,
        network: Some(Arc::new(RedirectNetwork { seen: seen.clone() })),
        websocket: None,
        refuse_connections: None,
        filesystem: None,
        assets: None,
        environment: Default::default(),
        header_heights: (nsh_core::Points(44.0), nsh_core::Points(96.0)),
        limits: nsh_engine::Limits::default(),
        ui_sets: Vec::new(),
        runtime: None,
        support_dir: None,
        cache: nsh_engine::CacheOptions::off(),
        storage: None,
        clock: Default::default(),
        context: Default::default(),
        pinned: Default::default(),
        clipboard: None,
        host: Default::default(),
        picker: None,
        audio: None,
        windows: None,
        login_item: None,
        data_dir: None,
    };
    let _engine = Engine::start(config, || ApproxTextEngine, Sink(tx)).unwrap();
    assert_eq!(
        texts(&rx.recv_timeout(Duration::from_secs(5)).unwrap()),
        ["loading"]
    );
    let result = texts(&rx.recv_timeout(Duration::from_secs(5)).unwrap()).join("");
    let parts: Vec<&str> = result.split(" | ").collect();
    assert_eq!(
        parts[0], "ERR_ACCESS_DENIED https://api.example.com/private",
        "{result}"
    );
    assert_eq!(parts[1], "ERR_ACCESS_DENIED", "{result}");
    assert_eq!(parts[2], "ERR_ACCESS_DENIED", "{result}");
    // Granted as resolved, and requested as resolved: no font in the
    // stand-in's answer, but no refusal either.
    assert_ne!(parts[3], "ERR_ACCESS_DENIED", "{result}");
    assert_eq!(
        *seen.lock().unwrap(),
        ["https://api.example.com/public/f.woff2"]
    );
}

/// A Rust component whose task fetches: the echo's text shows, and the slow
/// request is cancelled with the task that waited for it.
#[nsh_core::element::component]
fn Fetcher() -> impl nsh_core::element::IntoElement {
    use nsh_core::prelude::*;
    let shown = signal(SharedString::from("loading"));
    spawn(async move {
        let slow = spawn(fetch("https://example.com/slow"));
        let echo = fetch(HttpRequest::new("put", "https://example.com/echo").body("hi")).await;
        slow.cancel();
        shown.set(match echo {
            Ok(response) => format!("{} {}", response.status(), response.text()).into(),
            Err(error) => error.into(),
        });
    });
    text(move || shown.get())
}

#[test]
fn rust_components_fetch_through_the_platform_network() {
    let network = Arc::new(EchoNetwork::default());
    let cancelled = network.cancelled.clone();
    let follows = network.follows.clone();
    let (tx, rx) = mpsc::channel();
    let config = EngineConfig {
        app: nsh_engine::App::Rust(nsh_core::element::Root::of::<Fetcher>()),
        viewport: Size::new(px(320.0), px(480.0)),
        trace: false,
        content_culling: false,
        network: Some(network),
        websocket: None,
        refuse_connections: None,
        filesystem: None,
        assets: None,
        environment: Default::default(),
        header_heights: (nsh_core::Points(44.0), nsh_core::Points(96.0)),
        limits: nsh_engine::Limits::default(),
        ui_sets: Vec::new(),
        runtime: None,
        support_dir: None,
        cache: nsh_engine::CacheOptions::off(),
        storage: None,
        clock: Default::default(),
        context: Default::default(),
        pinned: Default::default(),
        clipboard: None,
        host: Default::default(),
        picker: None,
        audio: None,
        windows: None,
        login_item: None,
        data_dir: None,
    };
    let _engine = Engine::start(config, || ApproxTextEngine, Sink(tx)).unwrap();
    let mut shown = Vec::new();
    while !shown.iter().any(|t: &String| t.starts_with("200")) {
        let batch = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("no response");
        shown.extend(texts(&batch));
    }
    assert_eq!(shown.last().unwrap(), "200 PUT https://example.com/echo hi");
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while cancelled.lock().unwrap().is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "slow request not cancelled"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(*cancelled.lock().unwrap(), ["https://example.com/slow"]);
    // A Rust app reaches what the platform allows: its requests go out as
    // they are, and the platform follows their redirects.
    assert_eq!(*follows.lock().unwrap(), [true, true]);
}
