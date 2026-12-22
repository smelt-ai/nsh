//! Sandboxed guest JS VMs sharing one engine thread and one [`nsh_core::Core`].
//!
//! Each loaded plugin gets its own QuickJS runtime (`Script`), heap allocator,
//! `harden: true` sandbox, `Posts` queue, `HostChannel` and [`TenantId`] in
//! [`nsh_core::Core`], while sharing dense ID counters ([`nsh_js::SharedIds`])
//! and the surface's single shadow tree, overlay stack, focus chain and
//! accessibility tree.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

use nsh_core::{
    ApplyError, Core, EventKind, EventPayload, NodeId, Op, PayloadValue, SHELL_TENANT, TenantId,
    TextEngine,
    desktop::Display,
    element::{JsEvent, Posts},
    js::Limits,
    platform::{Environment, FetchEvent},
    time::Instant,
};
use rustc_hash::FxHashMap;

use crate::{
    AppError, AppErrorKind, Bundle, EngineConfig, HostChannel, Message, MountSink, State,
    host_channel::HostAttachment,
    script::{self, RequestId, Script},
};

/// Engine-level resources retained by [`crate::Driver`] so sandboxed guest
/// plugin VMs can be spawned dynamically on the engine thread.
pub(crate) struct PluginHostEnv<M: TextEngine + 'static> {
    pub(crate) ui_sets: Vec<nsh_core::element::Registry>,
    pub(crate) text_engine: Rc<M>,
    pub(crate) stop: Arc<AtomicBool>,
    #[cfg(any(feature = "js-core", all(feature = "browser", target_arch = "wasm32")))]
    pub(crate) app_url: nsh_core::url_scheme::AppUrlCell,
    pub(crate) websocket: Option<Arc<dyn nsh_core::websocket::WebSocketTransport>>,
    pub(crate) refuse_connections: Option<nsh_core::element::RefuseConnections>,
    pub(crate) filesystem: Option<Arc<dyn nsh_core::filesystem::FileSystem>>,
    pub(crate) data_dir: Option<std::path::PathBuf>,
}

impl<M: TextEngine + 'static> PluginHostEnv<M> {
    pub(crate) fn new(
        config: &EngineConfig,
        text_engine: Rc<M>,
        stop: Arc<AtomicBool>,
        #[cfg(any(feature = "js-core", all(feature = "browser", target_arch = "wasm32")))]
        app_url: nsh_core::url_scheme::AppUrlCell,
    ) -> Self {
        Self {
            ui_sets: config.ui_sets.clone(),
            text_engine,
            stop,
            #[cfg(any(feature = "js-core", all(feature = "browser", target_arch = "wasm32")))]
            app_url,
            websocket: config.websocket.clone(),
            refuse_connections: config.refuse_connections.clone(),
            filesystem: config.filesystem.clone(),
            data_dir: crate::data_dir(config),
        }
    }
}

/// Sliding window length for guest CPU throttling.
const CPU_WINDOW: Duration = Duration::from_secs(1);

/// Default per-call CPU budget for sandboxed guest plugin VMs.
pub const DEFAULT_PLUGIN_CALL_BUDGET: Duration = Duration::from_millis(80);
/// Default load budget for sandboxed guest plugin VMs.
pub const DEFAULT_PLUGIN_LOAD_BUDGET: Duration = Duration::from_millis(250);
/// Default QuickJS heap ceiling for sandboxed guest plugin VMs (64 MiB).
pub const DEFAULT_PLUGIN_MEMORY_BYTES: usize = 64 << 20;
/// Default core node + text-run ceiling for sandboxed guest plugin VMs.
pub const DEFAULT_PLUGIN_MAX_NODES: usize = 10_000;
/// Default cumulative CPU time a guest plugin may burn in one [`CPU_WINDOW`].
pub const DEFAULT_PLUGIN_CPU_WINDOW: Duration = Duration::from_millis(250);

/// Configuration for loading one sandboxed guest plugin VM into an engine.
#[derive(Debug, Clone)]
pub struct PluginConfig {
    /// Opaque caller-chosen identifier (reloading the same id replaces it).
    pub id: String,
    /// The plugin's JS bundle and capability policy.
    pub bundle: Bundle,
    /// Resource ceilings for this plugin's QuickJS VM and Core node quota.
    pub limits: Limits,
    /// Dedicated `nsh/host` channel for this plugin.
    pub host: HostChannel,
    /// Maximum cumulative JS CPU time allowed inside any 1-second rolling
    /// window (`None` disables sliding-window throttling; per-call
    /// `limits.call_budget` still applies).
    pub cpu_window_budget: Option<Duration>,
}

impl PluginConfig {
    /// Creates a plugin config with hardened plugin defaults (64 MiB heap,
    /// 80 ms per-call fuse, 250 ms/s rolling CPU budget, 10k node cap).
    pub fn new(id: impl Into<String>, bundle: Bundle) -> Self {
        Self {
            id: id.into(),
            bundle,
            limits: Limits {
                memory_bytes: DEFAULT_PLUGIN_MEMORY_BYTES,
                load_budget: DEFAULT_PLUGIN_LOAD_BUDGET,
                call_budget: DEFAULT_PLUGIN_CALL_BUDGET,
                max_nodes: DEFAULT_PLUGIN_MAX_NODES,
                ..Limits::default()
            },
            host: HostChannel::new(),
            cpu_window_budget: Some(DEFAULT_PLUGIN_CPU_WINDOW),
        }
    }

    /// Overrides the VM and node resource limits.
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Attaches a dedicated [`HostChannel`] for `nsh/host`.
    pub fn with_host(mut self, host: HostChannel) -> Self {
        self.host = host;
        self
    }

    /// Overrides the rolling 1-second CPU budget (`None` disables it).
    pub fn with_cpu_window_budget(mut self, budget: Option<Duration>) -> Self {
        self.cpu_window_budget = budget;
        self
    }
}

/// Rolling 1-second CPU time accumulator for one guest plugin VM.
struct CpuWindow {
    budget: Option<Duration>,
    window_start: Cell<Instant>,
    spent: Cell<Duration>,
}

impl CpuWindow {
    fn new(budget: Option<Duration>) -> Self {
        Self {
            budget,
            window_start: Cell::new(Instant::now()),
            spent: Cell::new(Duration::ZERO),
        }
    }

    /// Charges `elapsed` to the current window; returns an error reason if the
    /// plugin exceeded its rolling budget.
    fn charge(&self, elapsed: Duration) -> Option<String> {
        let budget = self.budget?;
        let now = Instant::now();
        if now.saturating_duration_since(self.window_start.get()) >= CPU_WINDOW {
            self.window_start.set(now);
            self.spent.set(Duration::ZERO);
        }
        let spent = self.spent.get().saturating_add(elapsed);
        self.spent.set(spent);
        (spent > budget).then(|| {
            format!(
                "plugin exceeded rolling CPU budget ({} ms / {} ms window)",
                budget.as_millis(),
                CPU_WINDOW.as_millis()
            )
        })
    }
}

/// Whether `op` made or detached nodes ([`crate::changes_nodes`]) or took
/// a plugin's views out of their slot: only then can its VM hold node
/// cycles that wait for the collector to free their views.
pub(crate) fn changes_nodes(op: &Op) -> bool {
    crate::changes_nodes(op) || matches!(op, Op::DetachSlot { .. })
}

/// One live guest plugin VM running on the engine thread.
pub(crate) struct PluginVm {
    pub(crate) id: String,
    pub(crate) tenant: TenantId,
    pub(crate) script: Script,
    pub(crate) access: Arc<nsh_core::access::Access>,
    posts: Posts,
    _host: HostAttachment,
    /// A commit since its last collection made or detached nodes
    /// ([`changes_nodes`]).
    nodes_changed_since_gc: Cell<bool>,
    cpu: CpuWindow,
}

impl PluginVm {
    /// Runs `f` against this guest VM and charges its elapsed time against the
    /// rolling CPU window.
    #[inline]
    pub(crate) fn run_charged<R>(&self, f: impl FnOnce(&Script) -> R) -> R {
        let start = Instant::now();
        let out = f(&self.script);
        let elapsed = start.elapsed();
        if self.script.fatal().is_none()
            && let Some(reason) = self.cpu.charge(elapsed)
        {
            self.script.stop(reason);
        }
        out
    }
}

/// The guest plugin VMs hosted inside one engine.
pub(crate) struct Plugins {
    vms: FxHashMap<TenantId, PluginVm>,
    by_id: FxHashMap<String, TenantId>,
    /// Deterministic iteration order for commits, timers and broadcasts.
    order: Vec<TenantId>,
    next_tenant: TenantId,
    gc_cursor: usize,
    #[cfg(feature = "js-core")]
    shared_ids: nsh_js::SharedIds,
}

impl Plugins {
    pub(crate) fn new() -> Self {
        Self {
            vms: FxHashMap::default(),
            by_id: FxHashMap::default(),
            order: Vec::new(),
            next_tenant: 1,
            gc_cursor: 0,
            #[cfg(feature = "js-core")]
            shared_ids: nsh_js::SharedIds::new(),
        }
    }

    #[cfg(feature = "js-core")]
    pub(crate) fn shared_ids(&self) -> nsh_js::SharedIds {
        self.shared_ids.clone()
    }

    fn is_empty(&self) -> bool {
        self.vms.is_empty()
    }

    /// Allocates the next unused non-zero [`TenantId`].
    fn alloc_tenant(&mut self) -> Option<TenantId> {
        for _ in 0..u16::MAX {
            let candidate = self.next_tenant;
            self.next_tenant = self.next_tenant.wrapping_add(1);
            if self.next_tenant == SHELL_TENANT {
                self.next_tenant = 1;
            }
            if candidate != SHELL_TENANT && !self.vms.contains_key(&candidate) {
                return Some(candidate);
            }
        }
        None
    }

    fn insert(&mut self, vm: PluginVm) {
        let tenant = vm.tenant;
        self.by_id.insert(vm.id.clone(), tenant);
        self.order.push(tenant);
        self.vms.insert(tenant, vm);
    }

    fn remove_tenant(&mut self, tenant: TenantId) -> Option<PluginVm> {
        let vm = self.vms.remove(&tenant)?;
        self.by_id.remove(&vm.id);
        self.order.retain(|&t| t != tenant);
        Some(vm)
    }

    /// The VMs in the order they were loaded.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &PluginVm> {
        self.order.iter().filter_map(|tenant| self.vms.get(tenant))
    }

    /// Runs `f` in the VM of `tenant`, charged to it.
    pub(crate) fn run(&self, tenant: TenantId, f: impl FnOnce(&Script)) {
        if let Some(vm) = self.vms.get(&tenant) {
            vm.run_charged(f);
        }
    }

    pub(crate) fn has_dirty_gc(&self) -> bool {
        self.vms.values().any(|vm| vm.nodes_changed_since_gc.get())
    }

    /// Unloads a guest plugin VM by id and cleans its entire tenant subtree.
    pub(crate) fn unload<M: TextEngine>(
        &mut self,
        id: &str,
        core: &mut Core<M>,
        net: &mut crate::Net,
    ) {
        if let Some(&tenant) = self.by_id.get(id)
            && let Some(vm) = self.remove_tenant(tenant)
        {
            net.cancel_tenant(tenant);
            teardown_vm(vm, core);
        }
    }

    /// Runs cycle collection on at most one dirty guest VM per turn (round-robin),
    /// returning the collected plugin id, leaving idle and non-dirty guest VMs untouched.
    pub(crate) fn collect_one_dirty_gc(&mut self) -> Option<String> {
        let len = self.order.len();
        for offset in 0..len {
            let idx = (self.gc_cursor + offset) % len;
            if let Some(vm) = self.vms.get(&self.order[idx])
                && vm.nodes_changed_since_gc.get()
            {
                vm.script.collect_garbage();
                vm.nodes_changed_since_gc.set(false);
                self.gc_cursor = (idx + 1) % len;
                return Some(vm.id.clone());
            }
        }
        None
    }

    /// Tears down every guest VM whose `fatal()` is set (OOM, CPU fuse trip,
    /// quota overrun or tenant violation), freeing its QuickJS heap and
    /// cascading removal of all its nodes, components and animations from `core`.
    /// Returns `true` when at least one plugin was reaped.
    pub(crate) fn reap_stopped<M: TextEngine>(
        &mut self,
        core: &mut Core<M>,
        sink: &dyn MountSink,
        net: &mut crate::Net,
    ) -> bool {
        let stopped: Vec<TenantId> = self
            .iter()
            .filter(|vm| vm.script.fatal().is_some())
            .map(|vm| vm.tenant)
            .collect();
        for &tenant in &stopped {
            if let Some(vm) = self.remove_tenant(tenant) {
                net.cancel_tenant(tenant);
                let reason = vm.script.fatal().unwrap_or_default();
                let message = format!("[plugin:{}] {reason}", vm.id);
                sink.report(
                    &AppError::new(AppErrorKind::Stopped, &message)
                        .with_plugin(Some(vm.id.clone())),
                );
                vm.posts.close();
                drop(vm);
                core.clear_tenant(tenant);
            }
        }
        !stopped.is_empty()
    }
}

/// The engine's JS: the app's VM and the plugins' VMs sharing its core.
/// The engine reaches JS through this alone, which settles for each call
/// whether it is the app's, every VM's or the one owning the node it
/// names; a call the app's [`Script`] gains does not compile here until
/// that is settled, so the plugins never miss one unnoticed.
pub(crate) struct Scripts {
    pub(crate) app: Script,
    /// The app's posted calls: the core's queue again after a plugin's ops.
    app_posts: Posts,
    pub(crate) plugins: Plugins,
    /// What plugins loaded later start with.
    lazy_rows: Cell<bool>,
    displays: RefCell<Arc<[Display]>>,
}

impl Scripts {
    pub(crate) fn new(
        app: Script,
        app_posts: Posts,
        plugins: Plugins,
        lazy_rows: bool,
        displays: Arc<[Display]>,
    ) -> Self {
        Self {
            app,
            app_posts,
            plugins,
            lazy_rows: Cell::new(lazy_rows),
            displays: RefCell::new(displays),
        }
    }

    // The app's alone.

    pub(crate) fn take_ops(&self, out: &mut Vec<Op>) {
        self.app.take_ops(out);
    }

    pub(crate) fn take_fonts(&self, out: &mut Vec<String>) {
        self.app.take_fonts(out);
    }

    pub(crate) fn take_chunk_requests(&self, out: &mut Vec<String>) {
        self.app.take_chunk_requests(out);
    }

    pub(crate) fn chunk(&self, chunk: Result<crate::Chunk, (String, String)>) {
        self.app.chunk(chunk);
    }

    pub(crate) fn hot_update(&self, update: crate::HotUpdate, sink: &dyn MountSink) {
        self.app.hot_update(update, sink);
    }

    pub(crate) fn report(
        &self,
        sink: &dyn MountSink,
        kind: AppErrorKind,
        what: &str,
        message: &str,
    ) {
        self.app.report(sink, kind, what, message);
    }

    pub(crate) fn fatal(&self) -> Option<String> {
        self.app.fatal()
    }

    pub(crate) fn stop(&self, reason: String) {
        self.app.stop(reason);
    }

    pub(crate) fn heap_usage(&self) -> (u64, u64) {
        self.app.heap_usage()
    }

    pub(crate) fn heap_bytes(&self) -> u64 {
        self.app.heap_bytes()
    }

    pub(crate) fn take_auto_gcs(&self) -> (u32, std::time::Duration) {
        self.app.take_auto_gcs()
    }

    pub(crate) fn collect_garbage(&self) {
        self.app.collect_garbage();
    }

    pub(crate) fn set_perf_stats(&self, stats: Option<&nsh_core::platform::PerfStats>) {
        self.app.set_perf_stats(stats);
    }

    pub(crate) fn set_fps_enabled(&self, enabled: bool) {
        self.app.set_fps_enabled(enabled);
    }

    pub(crate) fn set_input_modality(&self, modality: nsh_core::platform::InputModality) {
        self.app.set_input_modality(modality);
    }

    pub(crate) fn host_event(&self, name: &str, data: nsh_core::JsonValue) {
        self.app.host_event(name, data);
    }

    pub(crate) fn host_reply(
        &self,
        id: u64,
        result: Result<nsh_core::host_channel::HostAnswer, String>,
    ) {
        self.app.host_reply(id, result);
    }

    /// A plugin's list keys are its own: the selection names the app's.
    pub(crate) fn list_item_key(
        &self,
        list: NodeId,
        index: u32,
    ) -> nsh_core::selection::ListItemKey {
        self.app.list_item_key(list, index)
    }

    // Every VM's.

    pub(crate) fn run_system(&self) {
        self.app.run_system();
        for vm in self.plugins.iter() {
            vm.run_charged(Script::run_system);
        }
    }

    pub(crate) fn run_posted(&self) {
        self.app.run_posted();
        for vm in self.plugins.iter().filter(|vm| vm.script.has_posted()) {
            vm.run_charged(Script::run_posted);
        }
    }

    pub(crate) fn run_timers(&self, now: Instant) {
        self.app.run_timers(now);
        for vm in self.plugins.iter() {
            if vm.script.next_timer().is_some_and(|due| due <= now) {
                vm.run_charged(|s| s.run_timers(now));
            }
        }
    }

    pub(crate) fn run_frame(&self, at: Instant) {
        self.app.run_frame(at);
        for vm in self.plugins.iter().filter(|vm| vm.script.wants_frame()) {
            vm.run_charged(|s| s.run_frame(at));
        }
    }

    pub(crate) fn has_posted(&self) -> bool {
        self.app.has_posted() || self.plugins.iter().any(|vm| vm.script.has_posted())
    }

    pub(crate) fn has_pending_ops(&self) -> bool {
        self.app.has_pending_ops() || self.plugins.iter().any(|vm| vm.script.has_pending_ops())
    }

    pub(crate) fn wants_frame(&self) -> bool {
        self.app.wants_frame() || self.plugins.iter().any(|vm| vm.script.wants_frame())
    }

    pub(crate) fn next_timer(&self) -> Option<Instant> {
        std::iter::once(&self.app)
            .chain(self.plugins.iter().map(|vm| &vm.script))
            .filter_map(Script::next_timer)
            .min()
    }

    pub(crate) fn set_environment(&self, environment: &Environment) {
        self.app.set_environment(environment);
        for vm in self.plugins.iter() {
            vm.run_charged(|s| s.set_environment(environment));
        }
    }

    pub(crate) fn set_displays(&self, displays: &[Display]) {
        *self.displays.borrow_mut() = displays.into();
        self.app.set_displays(displays);
        for vm in self.plugins.iter() {
            vm.run_charged(|s| s.set_displays(displays));
        }
    }

    pub(crate) fn set_tokens(&self, tokens: Arc<nsh_core::element::Tokens>) {
        for vm in self.plugins.iter() {
            vm.run_charged(|s| s.set_tokens(tokens.clone()));
        }
        self.app.set_tokens(tokens);
    }

    pub(crate) fn set_theme_tokens(&self, theme: nsh_core::element::ThemeTokens) {
        for vm in self.plugins.iter() {
            vm.run_charged(|s| s.set_theme_tokens(theme.clone()));
        }
        self.app.set_theme_tokens(theme);
    }

    pub(crate) fn set_lazy_rows(&self, lazy: bool) {
        self.lazy_rows.set(lazy);
        self.app.set_lazy_rows(lazy);
        for vm in self.plugins.iter() {
            vm.script.set_lazy_rows(lazy);
        }
    }

    // The VM's that owns what it names.

    pub(crate) fn fetch_event(&self, tenant: TenantId, id: RequestId, event: FetchEvent) {
        if tenant == SHELL_TENANT {
            self.app.fetch_event(id, event);
        } else {
            self.plugins.run(tenant, |s| s.fetch_event(id, event));
        }
    }

    pub(crate) fn fetch_refused(&self, tenant: TenantId, id: RequestId, message: &str, url: &str) {
        if tenant == SHELL_TENANT {
            self.app.fetch_refused(id, message, url);
        } else {
            self.plugins
                .run(tenant, |s| s.fetch_refused(id, message, url));
        }
    }

    fn run_in<M: TextEngine>(&self, core: &Core<M>, id: NodeId, f: impl FnOnce(&Script)) {
        match core.node_tenant(id) {
            SHELL_TENANT => f(&self.app),
            tenant => self.plugins.run(tenant, f),
        }
    }

    /// An event goes to the VM owning its node; a context menu's to the
    /// one that showed it, its close to all; a shortcut's to the one that
    /// bound it, with the ids the plugin gave them.
    pub(crate) fn dispatch_event<M: TextEngine>(
        &self,
        core: &Core<M>,
        id: NodeId,
        event: EventKind,
        payload: &EventPayload,
    ) {
        if id == nsh_core::ROOT_ID && !self.plugins.is_empty() {
            match (event, payload) {
                (EventKind::Menu, EventPayload::Map(fields)) => {
                    if fields
                        .iter()
                        .any(|(k, v)| *k == "closed" && *v == PayloadValue::Bool(true))
                    {
                        self.app.dispatch_event(id, event, payload);
                        for vm in self.plugins.iter() {
                            vm.run_charged(|s| s.dispatch_event(id, event, payload));
                        }
                        return;
                    }
                    let item = fields.iter().find_map(|(k, v)| match v {
                        PayloadValue::Number(n) if *k == "id" => Some(*n as u32),
                        _ => None,
                    });
                    if let Some((tenant, own)) = item.and_then(|item| core.guest_menu_item(item)) {
                        let fields = fields
                            .iter()
                            .map(|(k, v)| match *k {
                                "id" => (*k, PayloadValue::Number(f64::from(own))),
                                _ => (*k, v.clone()),
                            })
                            .collect();
                        let payload = EventPayload::Map(fields);
                        self.plugins
                            .run(tenant, |s| s.dispatch_event(id, event, &payload));
                        return;
                    }
                }
                (EventKind::KeyCommand, EventPayload::Value(PayloadValue::Number(binding))) => {
                    if let Some((tenant, own)) = core.guest_key_binding(*binding as u32) {
                        let payload = EventPayload::Value(PayloadValue::Number(f64::from(own)));
                        self.plugins
                            .run(tenant, |s| s.dispatch_event(id, event, &payload));
                        return;
                    }
                }
                _ => {}
            }
        }
        self.run_in(core, id, |s| s.dispatch_event(id, event, payload));
    }

    pub(crate) fn bind_list<M: TextEngine>(
        &self,
        core: &Core<M>,
        list: NodeId,
        binds: &[(u32, u32)],
    ) {
        self.run_in(core, list, |s| s.bind_list(list, binds));
    }

    /// What the core gives JS (rows, an async reply, a component's render)
    /// goes to the VM(s) owning it.
    pub(crate) fn deliver<M: TextEngine>(&self, core: &mut Core<M>, event: JsEvent) {
        if self.plugins.is_empty() {
            self.app.deliver(event);
            return;
        }
        let deliver = |tenant, event| match tenant {
            SHELL_TENANT => self.app.deliver(event),
            tenant => self.plugins.run(tenant, |s| s.deliver(event)),
        };
        match event {
            JsEvent::Rows(ids) => {
                let mut by_tenant: FxHashMap<TenantId, Vec<NodeId>> = FxHashMap::default();
                for id in ids {
                    by_tenant.entry(core.node_tenant(id)).or_default().push(id);
                }
                for (tenant, group) in by_tenant {
                    deliver(tenant, JsEvent::Rows(group));
                }
            }
            JsEvent::Reply { call, result } => {
                deliver(core.take_call_tenant(call), JsEvent::Reply { call, result });
            }
            other => {
                let host = match &other {
                    JsEvent::Component { host, .. }
                    | JsEvent::Children { host, .. }
                    | JsEvent::Render { host, .. }
                    | JsEvent::Unrender { host, .. } => *host,
                    _ => nsh_core::ROOT_ID,
                };
                deliver(core.node_tenant(host), other);
            }
        }
    }

    /// Finished animations go to the VM(s) that started them.
    pub(crate) fn animations_finished<M: TextEngine>(
        &self,
        core: &mut Core<M>,
        finished: &[nsh_core::animation::Finished],
    ) {
        if self.plugins.is_empty() {
            self.app.animations_finished(finished);
            return;
        }
        let mut by_tenant: FxHashMap<TenantId, Vec<nsh_core::animation::Finished>> =
            FxHashMap::default();
        for f in finished {
            by_tenant
                .entry(core.take_anim_tenant(f.animation))
                .or_default()
                .push(*f);
        }
        for (tenant, group) in by_tenant {
            match tenant {
                SHELL_TENANT => self.app.animations_finished(&group),
                tenant => self.plugins.run(tenant, |s| s.animations_finished(&group)),
            }
        }
    }

    /// Applies each plugin's queued ops under its own tenant and posts
    /// queue (the app's ops went first), stopping only the plugin a fatal
    /// error is of. Returns how many ops it applied.
    pub(crate) fn apply_plugin_ops<M: TextEngine>(
        &self,
        core: &mut Core<M>,
        ops: &mut Vec<Op>,
    ) -> usize {
        let mut total = 0;
        for vm in self.plugins.iter() {
            vm.script.take_ops(ops);
            if ops.is_empty() {
                continue;
            }
            total += ops.len();
            if ops.iter().any(changes_nodes) {
                vm.nodes_changed_since_gc.set(true);
            }
            core.set_posts(vm.posts.clone());
            let mut drained = ops.drain(..);
            while let Some(op) = drained.next() {
                let kind = op_debug_tag(&op);
                match core.apply_as(vm.tenant, op) {
                    Ok(()) => {}
                    Err(err) if err.is_fatal() => {
                        core.discard_ops(drained.by_ref());
                        vm.script.stop(match err {
                            ApplyError::TooManyNodes(max) => {
                                format!("the app created more than {max} nodes and was stopped")
                            }
                            ApplyError::TooDeep(max) => {
                                format!("the app nested views more than {max} deep and was stopped")
                            }
                            ApplyError::TenantViolation(id) => format!(
                                "plugin attempted unauthorized {kind} on node {id} and was stopped"
                            ),
                            other => {
                                format!("the app sent an invalid op ({other:?}) and was stopped")
                            }
                        });
                        break;
                    }
                    Err(err) => log::error!("invalid op: {err:?}"),
                }
            }
            drop(drained);
            crate::release_spare_ops(ops);
        }
        if total > 0 {
            core.set_posts(self.app_posts.clone());
        }
        total
    }
}

/// Loads (or replaces) a sandboxed guest plugin VM on the engine thread.
pub(crate) fn load_plugin<M: TextEngine + 'static>(
    scripts: &mut Scripts,
    state: &mut State<Rc<M>>,
    env: &PluginHostEnv<M>,
    sink: &Rc<dyn MountSink>,
    plugin: PluginConfig,
) {
    scripts
        .plugins
        .unload(&plugin.id, &mut state.core, &mut state.net);
    let Some(tenant) = scripts.plugins.alloc_tenant() else {
        log::error!(
            "too many concurrent plugins loaded; refused `{}`",
            plugin.id
        );
        return;
    };
    state
        .core
        .set_tenant_max_nodes(tenant, plugin.limits.max_nodes);
    let posts = Posts::new();
    let wake_tx = state.net.tx.clone();
    posts.set_notify(Arc::new(move || {
        let _ = wake_tx.send(Message::Wake);
    }));
    let tx = state.net.tx.clone();
    let attachment = plugin.host.attach_tenant(tenant, tx.clone());
    #[cfg(any(feature = "js-core", all(feature = "browser", target_arch = "wasm32")))]
    let system = {
        let system_tx = tx.clone();
        let bridge = plugin.host.bridge_tenant(tenant, tx);
        script::SystemConfig {
            access: plugin.bundle.policy.access(),
            websocket: env.websocket.clone(),
            refuse_connections: env.refuse_connections.clone(),
            filesystem: env.filesystem.clone(),
            updater: None,
            extensions: crate::extension_states(&plugin.bundle),
            app_url: env.app_url.clone(),
            data_dir: env.data_dir.clone(),
            // A plugin's bundle is no directory on disk: no `asset:/`
            // program of its runs.
            asset_base: None,
            // `${cacheDir}` is the app's own: a plugin has none.
            paths: crate::system_paths(
                plugin.bundle.system_paths.clone(),
                !plugin.bundle.policy.harden,
            ),
            wake: Arc::new(move || {
                let _ = system_tx.send(Message::Wake);
            }),
            host: Rc::new(bridge),
            lazy_rows: scripts.lazy_rows.get(),
            #[cfg(feature = "js-core")]
            shared_ids: Some(scripts.plugins.shared_ids()),
            #[cfg(feature = "js-core")]
            guest: true,
            #[cfg(feature = "js-core")]
            plugin_id: Some(plugin.id.clone()),
        }
    };
    #[cfg(not(any(feature = "js-core", all(feature = "browser", target_arch = "wasm32"))))]
    let system = script::SystemConfig;
    let displays = scripts.displays.borrow().clone();
    let Some((script, _)) = Script::start(
        &plugin.bundle,
        plugin.limits,
        &env.ui_sets,
        posts.clone(),
        &state.environment,
        &displays,
        state.js_tokens.clone(),
        state.core.theme_tokens(),
        env.text_engine.clone(),
        env.stop.clone(),
        sink.clone(),
        system,
    ) else {
        posts.close();
        state.core.clear_tenant(tenant);
        return;
    };
    if let Some(reason) = script.fatal() {
        let message = format!("[plugin:{}] {reason}", plugin.id);
        sink.report(
            &AppError::new(AppErrorKind::Stopped, &message).with_plugin(Some(plugin.id.clone())),
        );
        posts.close();
        drop(script);
        state.core.clear_tenant(tenant);
        return;
    }
    script.run_system();
    scripts.plugins.insert(PluginVm {
        id: plugin.id,
        tenant,
        script,
        access: Arc::new(plugin.bundle.policy.access()),
        posts,
        _host: attachment,
        nodes_changed_since_gc: Cell::new(true),
        cpu: CpuWindow::new(plugin.cpu_window_budget),
    });
}

/// Drops a removed plugin VM and cleans its entire [`Core`] tenant state.
pub(crate) fn teardown_vm<M: TextEngine>(vm: PluginVm, core: &mut Core<M>) {
    let tenant = vm.tenant;
    vm.posts.close();
    drop(vm);
    core.clear_tenant(tenant);
}

/// Short op kind label for tenant-violation diagnostics.
pub(crate) fn op_debug_tag(op: &nsh_core::Op) -> &'static str {
    use nsh_core::Op;
    match op {
        Op::Create { .. } => "Create",
        Op::CreateTemplate { .. } => "CreateTemplate",
        Op::CreateText { .. } => "CreateText",
        Op::Evaluate { .. } => "Evaluate",
        Op::Draw { .. } => "Draw",
        Op::SetText { .. } => "SetText",
        Op::SetStyle { .. } => "SetStyle",
        Op::SetProp { .. } => "SetProp",
        Op::Listen { .. } => "Listen",
        Op::SetListened { .. } => "SetListened",
        Op::Insert { .. } => "Insert",
        Op::Remove { .. } => "Remove",
        Op::Placeholder { .. } => "Placeholder",
        Op::Release { .. } => "Release",
        Op::AttachSlot { .. } => "AttachSlot",
        Op::DetachSlot { .. } => "DetachSlot",
        Op::Command { .. } => "Command",
        Op::Rust(_) => "Rust",
        Op::RenderCanvas { .. } => "RenderCanvas",
        Op::Animation(_) => "Animation",
    }
}

#[cfg(all(test, feature = "js-core"))]
mod tests {
    use std::sync::{Arc, Mutex};

    use nsh_core::{AttributedText, Points, Size, TextEngine, TextLayout, access::Capabilities};

    use crate::{
        App, AppError, Bundle, Engine, EngineConfig, HostChannel, MountSink, PluginConfig, Policy,
    };

    struct DummyText;
    impl TextEngine for DummyText {
        type Prepared = ();
        fn prepare(&self, _: &AttributedText) -> Self::Prepared {}
        fn measure(&self, _: &Self::Prepared, _: Option<Points>) -> Size<Points> {
            Size::new(Points(40.0), Points(16.0))
        }
        fn layout(&self, _: &Self::Prepared, _: Size<Points>) -> TextLayout {
            TextLayout(Arc::new(()))
        }
    }

    #[derive(Clone, Default)]
    struct DummySink(Arc<Mutex<Vec<AppError>>>);
    impl MountSink for DummySink {
        fn submit(&self, _: nsh_core::MountBatch) {}
        fn report(&self, err: &AppError) {
            self.0.lock().unwrap().push(err.clone());
        }
    }

    /// Runs everything sent to the engine before it.
    fn settle(engine: &Engine) {
        let (tx, rx) = std::sync::mpsc::channel();
        engine.control().flush(move |_| {
            let _ = tx.send(());
        });
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .expect("flush");
    }

    /// A host channel and what the plugin given it posts to `probe`.
    fn probe_channel() -> (HostChannel, Arc<Mutex<Vec<String>>>) {
        let heard = Arc::new(Mutex::new(Vec::new()));
        let ch = HostChannel::new();
        let log = heard.clone();
        ch.handle("probe", move |call| {
            let said = call.data().as_str().unwrap_or_default().to_owned();
            log.lock().unwrap().push(said);
        });
        (ch, heard)
    }

    /// The native views the platform holds after these items.
    fn live_views(items: &[nsh_core::MountItem]) -> usize {
        let mut live = std::collections::HashSet::new();
        for item in items {
            match item {
                nsh_core::MountItem::Create { id, .. } => {
                    live.insert(*id);
                }
                nsh_core::MountItem::Delete { id } => {
                    live.remove(id);
                }
                _ => {}
            }
        }
        live.len()
    }

    fn bundle_tsx(code: &str) -> Bundle {
        let compiled = nsh_bundler::compile_module("App.tsx", code, &[]).expect("compile");
        let mut policy = Policy::default();
        let mut declared = Capabilities::all();
        declared.host = vec!["probe".into()];
        policy.declared = Some(declared);
        Bundle::source(compiled).with_policy(policy)
    }

    #[test]
    fn guest_100_mount_slot_ops_never_touch_root() {
        let shell_tsx = r#"
import { host, mount, Scroll, Text, View } from "nsh";
const ROWS = Array.from({ length: 100 }, (_, i) => i);
function Shell() {
  host.post("probe", "shell.ready");
  return (
    <Scroll style={{ flex: 1 }}>
      {ROWS.map((i) => (
        <View testID={`row-${i}`} style={{ flexDirection: "column", width: 760 }}>
          <View style={{ height: 16 }}><Text>{`Session ${i}`}</Text></View>
          <View slotTarget={`row:${i}`} style={{ flexDirection: "row", gap: 4 }} />
        </View>
      ))}
    </Scroll>
  );
}
mount(Shell);
"#;
        let plugin_a_tsx = r##"
import { host, mountSlot, signal, Text, View } from "nsh";
const expanded = Array.from({ length: 100 }, () => signal(false));
for (let i = 0; i < 100; i++) {
  mountSlot(`row:${i}`, () => (
    <View
      testID={`pa-badge-${i}`}
      onPress={() => host.post("probe", `pa.click.${i}`)}
      style={{ width: 120, height: expanded[i]() ? 76 : 20, backgroundColor: "#224466" }}
    >
      <Text>{expanded[i]() ? `Expanded ${i}` : `Tag ${i}`}</Text>
    </View>
  ));
}
host.on("toggle", (d: any) => {
  expanded[d.row].set(!expanded[d.row]());
});
host.post("probe", "pa.ready");
"##;
        let sink = DummySink::default();
        let mut cfg = EngineConfig::new(App::Js(bundle_tsx(shell_tsx)));
        cfg.content_culling = true;
        cfg.ui_sets = vec![nsh_base::registry()];
        cfg.viewport = Size::new(Points(800.0), Points(600.0));
        cfg.environment.os = nsh_core::platform::Os::MacOs;
        let engine = Engine::start(cfg, || DummyText, sink.clone()).expect("engine");
        engine.control().set_content_culling(false);
        engine
            .control()
            .resize(Size::new(Points(800.0), Points(600.0)));
        engine.control().set_displays(vec![]);
        settle(&engine);

        let plugin_b_tsx = r##"
import { host, mountSlot, Text, View } from "nsh";
mountSlot("row:42", () => (
  <View testID="pb-badge-42" onPress={() => host.post("probe", "pb.click.42")} style={{ width: 80, height: 20 }}>
    <Text>Git</Text>
  </View>
));
host.post("probe", "pb.ready");
"##;
        let (ch_a, heard_a) = probe_channel();
        let (ch_b, heard_b) = probe_channel();
        engine
            .control()
            .load_plugin(PluginConfig::new("plugin-a", bundle_tsx(plugin_a_tsx)).with_host(ch_a));
        engine
            .control()
            .load_plugin(PluginConfig::new("plugin-b", bundle_tsx(plugin_b_tsx)).with_host(ch_b));
        let mut env2 = nsh_core::platform::Environment::default();
        env2.os = nsh_core::platform::Os::MacOs;
        env2.window = Size::new(Points(800.0), Points(600.0));
        engine.control().set_environment(env2);
        settle(&engine);
        let errors = sink.0.lock().unwrap().clone();
        assert!(errors.is_empty(), "errors: {errors:?}");
        assert_eq!(*heard_a.lock().unwrap(), ["pa.ready"]);
        assert_eq!(*heard_b.lock().unwrap(), ["pb.ready"]);
    }

    #[test]
    fn guest_layout_animation_animates_its_views_and_keeps_it_running() {
        let shell_tsx = r#"
import { mount, View } from "nsh";
mount(() => <View slotTarget="slot" style={{ width: 200, height: 100 }} />);
"#;
        let plugin_tsx = r#"
import { host, LayoutAnimation, mountSlot, signal, View } from "nsh";
const open = signal(false);
mountSlot("slot", () => <View style={{ width: 20, height: open() ? 60 : 20 }} />);
host.on("toggle", () => {
  LayoutAnimation.configureNext(LayoutAnimation.Presets.easeInEaseOut);
  open.set(!open());
});
"#;
        let sink = RecordingSink::default();
        let mut cfg = EngineConfig::new(App::Js(bundle_tsx(shell_tsx)));
        cfg.viewport = Size::new(Points(200.0), Points(100.0));
        cfg.environment.os = nsh_core::platform::Os::MacOs;
        let engine = Engine::start(cfg, || DummyText, sink.clone()).expect("engine");
        let ch = HostChannel::new();
        engine.control().load_plugin(
            PluginConfig::new("animates", bundle_tsx(plugin_tsx)).with_host(ch.clone()),
        );
        settle(&engine);
        sink.items.lock().unwrap().clear();
        ch.send("toggle", serde_json::Value::Null).unwrap();
        settle(&engine);
        let errs = sink.errors.lock().unwrap().clone();
        assert!(errs.is_empty(), "errors: {errs:?}");
        // The view grows to 60 in a batch led by a layout animation.
        let (grown, animated) = {
            let items = sink.items.lock().unwrap();
            let at = items
                .iter()
                .position(|i| {
                    matches!(i, nsh_core::MountItem::Frame { frame, .. }
                        if frame.size.height == Points(60.0))
                })
                .unwrap_or_else(|| panic!("no frame grew to 60: {items:?}"));
            let nsh_core::MountItem::Frame { id, .. } = items[at] else {
                unreachable!()
            };
            let animated = items[..at]
                .iter()
                .any(|i| matches!(i, nsh_core::MountItem::LayoutAnimation(_)));
            (id, animated)
        };
        assert!(animated, "the grown frame came without a layout animation");
        // Still running: the next toggle shrinks it back.
        ch.send("toggle", serde_json::Value::Null).unwrap();
        settle(&engine);
        let last = sink
            .items
            .lock()
            .unwrap()
            .iter()
            .rev()
            .find_map(|i| match i {
                nsh_core::MountItem::Frame { id, frame } if *id == grown => Some(frame.size.height),
                _ => None,
            });
        assert_eq!(last, Some(Points(20.0)));
    }

    #[derive(Clone, Default)]
    struct RecordingSink {
        items: Arc<Mutex<Vec<nsh_core::MountItem>>>,
        errors: Arc<Mutex<Vec<AppError>>>,
    }
    impl MountSink for RecordingSink {
        fn submit(&self, batch: nsh_core::MountBatch) {
            self.items.lock().unwrap().extend(batch.items);
        }
        fn report(&self, err: &AppError) {
            self.errors.lock().unwrap().push(err.clone());
        }
    }

    /// A plugin's shortcuts join the app's table with ids of their own; a
    /// key of one runs in the plugin, the app's own in the shell; they
    /// leave the table as the plugin unbinds them.
    #[test]
    fn guest_shortcuts_run_in_the_plugin() {
        let shell_tsx = r#"
import { host, keymap, mount, View } from "nsh";
mount(() => <View slotTarget="slot" style={{ width: 200, height: 100 }} />);
keymap.bind("mod+k", () => host.post("probe", "k"));
"#;
        let plugin_tsx = r#"
import { host, keymap, mountSlot, View } from "nsh";
mountSlot("slot", () => <View style={{ width: 20, height: 20 }} />);
let off: (() => void) | undefined;
host.on("bind", () => {
  off = keymap.bind({ up: (e) => host.post("probe", e.keystroke) }, { when: "always" });
});
host.on("unbind", () => off?.());
"#;
        let sink = RecordingSink::default();
        let posts = Arc::new(Mutex::new(Vec::<String>::new()));
        let shell_channel = HostChannel::new();
        let heard = posts.clone();
        shell_channel.handle("probe", move |call| {
            heard.lock().unwrap().push(format!("shell:{}", call.data()));
        });
        let mut cfg = EngineConfig::new(App::Js(bundle_tsx(shell_tsx)));
        cfg.viewport = Size::new(Points(200.0), Points(100.0));
        cfg.environment.os = nsh_core::platform::Os::MacOs;
        cfg.host = shell_channel.clone();
        let engine = Engine::start(cfg, || DummyText, sink.clone()).expect("engine");
        let ch = HostChannel::new();
        let heard = posts.clone();
        ch.handle("probe", move |call| {
            heard
                .lock()
                .unwrap()
                .push(format!("plugin:{}", call.data()));
        });
        engine
            .control()
            .load_plugin(PluginConfig::new("keys", bundle_tsx(plugin_tsx)).with_host(ch.clone()));
        settle(&engine);
        let last_table = || -> Vec<u32> {
            sink.items
                .lock()
                .unwrap()
                .iter()
                .rev()
                .find_map(|item| match item {
                    nsh_core::MountItem::Keymap(k) => {
                        Some(k.bindings().iter().map(|b| b.id).collect())
                    }
                    _ => None,
                })
                .unwrap_or_default()
        };
        let errs = sink.errors.lock().unwrap().clone();
        assert!(errs.is_empty(), "errors: {errs:?}");
        assert_eq!(last_table(), [1]);
        ch.send("bind", serde_json::Value::Null).unwrap();
        settle(&engine);
        let table = last_table();
        // The app's first, then the plugin's under an id of its own (the
        // plugin counts from 1 too).
        let [1, ours] = table.as_slice() else {
            panic!("{table:?}");
        };
        let ours = *ours;
        assert_ne!(ours, 1);
        let key = |id: u32| {
            engine.control().dispatch_event(
                nsh_core::ROOT_ID,
                nsh_core::EventKind::KeyCommand,
                nsh_core::EventPayload::Value(nsh_core::PayloadValue::Number(f64::from(id))),
            );
        };
        key(ours);
        key(1);
        settle(&engine);
        ch.send("unbind", serde_json::Value::Null).unwrap();
        settle(&engine);
        assert_eq!(last_table(), [1]);
        let errs = sink.errors.lock().unwrap().clone();
        assert!(errs.is_empty(), "errors: {errs:?}");
        assert_eq!(*posts.lock().unwrap(), ["plugin:\"up\"", "shell:\"k\""]);
    }

    /// A plugin's context menu shows; its chosen item runs in the plugin,
    /// not in the shell, whose menu ids are its own; its promise settles
    /// when it closes.
    #[test]
    fn guest_context_menu_runs_its_items() {
        let shell_tsx = r#"
import { host, mount, View } from "nsh";
import { Menu } from "nsh/desktop";
mount(() => <View slotTarget="slot" style={{ width: 200, height: 100 }} />);
host.on("menu", () => {
  Menu.popup([{ label: "Shell", onSelect: () => host.post("probe", "shell") }]);
});
"#;
        let plugin_tsx = r#"
import { host, mountSlot, View } from "nsh";
import { Menu } from "nsh/desktop";
mountSlot("slot", () => <View style={{ width: 20, height: 20 }} />);
host.on("menu", () => {
  Menu.popup([{ label: "Open", onSelect: () => host.post("probe", "open") }], { x: 4, y: 4 })
    .then(() => host.post("probe", "closed"));
});
"#;
        let sink = RecordingSink::default();
        let posts = Arc::new(Mutex::new(Vec::<String>::new()));
        let shell_channel = HostChannel::new();
        let heard = posts.clone();
        shell_channel.handle("probe", move |call| {
            heard.lock().unwrap().push(format!("shell:{}", call.data()));
        });
        let mut cfg = EngineConfig::new(App::Js(bundle_tsx(shell_tsx)));
        cfg.viewport = Size::new(Points(200.0), Points(100.0));
        cfg.environment.os = nsh_core::platform::Os::MacOs;
        cfg.host = shell_channel.clone();
        let engine = Engine::start(cfg, || DummyText, sink.clone()).expect("engine");
        let ch = HostChannel::new();
        let heard = posts.clone();
        ch.handle("probe", move |call| {
            heard
                .lock()
                .unwrap()
                .push(format!("plugin:{}", call.data()));
        });
        engine
            .control()
            .load_plugin(PluginConfig::new("menus", bundle_tsx(plugin_tsx)).with_host(ch.clone()));
        settle(&engine);
        // The shell's menu first: its item's id is the shell's.
        shell_channel.send("menu", serde_json::Value::Null).unwrap();
        settle(&engine);
        ch.send("menu", serde_json::Value::Null).unwrap();
        settle(&engine);
        let popups: Vec<u32> = sink
            .items
            .lock()
            .unwrap()
            .iter()
            .filter_map(|item| match item {
                nsh_core::MountItem::Command {
                    id: nsh_core::ROOT_ID,
                    command: nsh_core::Command::Desktop(desktop),
                } => match &**desktop {
                    nsh_core::desktop::DesktopCommand::PopupMenu { items, .. } => {
                        match items.first() {
                            Some(nsh_core::desktop::MenuItem::Action(a)) => Some(a.id),
                            _ => None,
                        }
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(popups.len(), 2, "{popups:?}");
        assert_ne!(popups[0], popups[1], "{popups:?}");
        let menu = |fields: Vec<(&'static str, nsh_core::PayloadValue)>| {
            engine.control().dispatch_event(
                nsh_core::ROOT_ID,
                nsh_core::EventKind::Menu,
                nsh_core::EventPayload::Map(fields),
            );
        };
        menu(vec![(
            "id",
            nsh_core::PayloadValue::Number(f64::from(popups[1])),
        )]);
        menu(vec![
            ("id", nsh_core::PayloadValue::Number(0.0)),
            ("closed", nsh_core::PayloadValue::Bool(true)),
        ]);
        settle(&engine);
        let errs = sink.errors.lock().unwrap().clone();
        assert!(errs.is_empty(), "errors: {errs:?}");
        assert_eq!(
            *posts.lock().unwrap(),
            ["plugin:\"open\"", "plugin:\"closed\""]
        );
    }

    /// What only the shell does to the whole window (a shortcut of the
    /// app's, here) throws where a plugin asks for it, with its stack; the
    /// plugin keeps running.
    #[test]
    fn guest_writing_the_root_throws_and_keeps_it_running() {
        let shell_tsx = r#"
import { mount, View } from "nsh";
mount(() => <View slotTarget="slot" style={{ width: 200, height: 100 }} />);
"#;
        let plugin_tsx = r#"
import { host, mountSlot, setColorScheme, View } from "nsh";
mountSlot("slot", () => <View style={{ width: 20, height: 20 }} />);
function goDark() {
  setColorScheme("dark");
}
host.on("bind", () => goDark());
host.on("ping", () => host.post("probe", "pong"));
"#;
        let sink = DummySink::default();
        let mut cfg = EngineConfig::new(App::Js(bundle_tsx(shell_tsx)));
        cfg.viewport = Size::new(Points(200.0), Points(100.0));
        cfg.environment.os = nsh_core::platform::Os::MacOs;
        let engine = Engine::start(cfg, || DummyText, sink.clone()).expect("engine");
        let (ch, heard) = probe_channel();
        engine
            .control()
            .load_plugin(PluginConfig::new("binds", bundle_tsx(plugin_tsx)).with_host(ch.clone()));
        ch.send("bind", serde_json::Value::Null).unwrap();
        settle(&engine);
        let errs = sink.0.lock().unwrap().clone();
        assert_eq!(errs.len(), 1, "errors: {errs:?}");
        assert_eq!(errs[0].kind, crate::AppErrorKind::Uncaught, "{errs:?}");
        let stack = errs[0].stack.as_deref().unwrap_or_default();
        assert!(stack.contains("goDark"), "{errs:?}");
        ch.send("ping", serde_json::Value::Null).unwrap();
        settle(&engine);
        assert_eq!(*heard.lock().unwrap(), ["pong"]);
    }

    #[test]
    fn guest_errors_tag_plugin_id_and_cleanup_failed_load() {
        let shell_tsx = r#"
import { mount, View } from "nsh";
mount(() => <View slotTarget="slot" style={{ width: 100, height: 40 }} />);
"#;
        let sink = RecordingSink::default();
        let mut cfg = EngineConfig::new(App::Js(bundle_tsx(shell_tsx)));
        cfg.viewport = Size::new(Points(200.0), Points(100.0));
        cfg.environment.os = nsh_core::platform::Os::MacOs;
        let engine = Engine::start(cfg, || DummyText, sink.clone()).expect("engine");
        settle(&engine);
        let views = || live_views(&sink.items.lock().unwrap());
        let baseline = views();

        // 1. Top-level throw: reports Load tagged with plugin id and tears down partial slot nodes.
        let bad_load = r#"
import { mountSlot, View } from "nsh";
mountSlot("slot", () => <View style={{ width: 20, height: 20 }} />);
throw new Error("top-boom");
"#;
        engine
            .control()
            .load_plugin(PluginConfig::new("broken-load", bundle_tsx(bad_load)));
        settle(&engine);
        assert_eq!(views(), baseline, "the failed load left views behind");
        {
            let errs = sink.errors.lock().unwrap();
            assert_eq!(errs.len(), 1, "errors: {errs:?}");
            assert_eq!(errs[0].kind, crate::AppErrorKind::Load);
            assert_eq!(errs[0].plugin.as_deref(), Some("broken-load"));
        }

        // 2. Top-level infinite loop: reports a single Stopped error tagged with plugin id.
        sink.errors.lock().unwrap().clear();
        let looper = r#"for (;;) {}"#;
        let mut looper_cfg = PluginConfig::new("looper", bundle_tsx(looper));
        looper_cfg.limits.load_budget = std::time::Duration::from_millis(40);
        engine.control().load_plugin(looper_cfg);
        settle(&engine);
        {
            let errs = sink.errors.lock().unwrap();
            assert_eq!(errs.len(), 1, "errors: {errs:?}");
            assert_eq!(errs[0].kind, crate::AppErrorKind::Stopped);
            assert_eq!(errs[0].plugin.as_deref(), Some("looper"));
        }

        // 3. Uncaught callback exception: reports Uncaught tagged with plugin id; plugin stays alive.
        sink.errors.lock().unwrap().clear();
        let uncaught = r#"
import { host } from "nsh";
host.on("poke", () => { throw new Error("cb-boom"); });
host.on("ping", () => host.post("probe", "pong"));
"#;
        let (ch, heard) = probe_channel();
        engine
            .control()
            .load_plugin(PluginConfig::new("uncaught", bundle_tsx(uncaught)).with_host(ch.clone()));
        ch.send("poke", serde_json::Value::Null).unwrap();
        ch.send("ping", serde_json::Value::Null).unwrap();
        settle(&engine);
        assert_eq!(*heard.lock().unwrap(), ["pong"]);
        {
            let errs = sink.errors.lock().unwrap();
            assert_eq!(errs.len(), 1, "errors: {errs:?}");
            assert_eq!(errs[0].kind, crate::AppErrorKind::Uncaught);
            assert_eq!(errs[0].plugin.as_deref(), Some("uncaught"));
        }

        // 4. Full rolldown bundle (with `_$setup` prologue) in a guest VM never touches ROOT_ID.
        sink.errors.lock().unwrap().clear();
        let before_bundled = views();
        let dir =
            std::env::temp_dir().join(format!("nsh-guest-bundle-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("nsh.json"), "{}").unwrap();
        std::fs::write(
            dir.join("App.tsx"),
            r#"import { mountSlot, View } from "nsh";
mountSlot("slot", () => <View style={{ width: 10, height: 10 }} />);
"#,
        )
        .unwrap();
        let bundled = nsh_bundler::bundle(&nsh_bundler::BundleOptions {
            entry: dir.join("App.tsx"),
            ..Default::default()
        })
        .expect("rolldown bundle");
        let _ = std::fs::remove_dir_all(&dir);
        engine
            .control()
            .load_plugin(PluginConfig::new("bundled", Bundle::source(bundled.code)));
        settle(&engine);
        let errs = sink.errors.lock().unwrap().clone();
        assert!(errs.is_empty(), "bundled guest errors: {errs:?}");
        assert!(views() > before_bundled, "the bundled guest showed nothing");
    }

    #[test]
    fn mount_slot_holder_fills_flex_containers_and_keeps_intrinsic_sizes() {
        let shell_src = r#"
import { mount, View } from "nsh";
mount(() => (
  <View style={{ width: 260, height: 600 }}>
    <View slotTarget="top" />
    <View slotTarget="fill" style={{ flex: 1, minHeight: 0 }} />
  </View>
));
"#;
        let plugin_src = r#"
import { host, mountSlot, Scroll, View } from "nsh";
mountSlot("top", () => (
  <View style={{ height: 48 }} onLayout={(e) => host.post("layout", { slot: "top", ...e })} />
));
mountSlot("fill", () => (
  <View style={{ flex: 1, minHeight: 0 }}>
    <Scroll
      style={{ flex: 1 }}
      onLayout={(e) => host.post("layout", { slot: "fill", ...e })}
    >
      <View style={{ height: 2000 }} />
    </Scroll>
  </View>
));
"#;
        let layouts: Arc<Mutex<Vec<serde_json::Value>>> = Arc::new(Mutex::new(Vec::new()));
        let ch = HostChannel::new();
        {
            let layouts = layouts.clone();
            ch.handle("layout", move |call| {
                layouts.lock().unwrap().push(call.data().clone());
                call.resolve(serde_json::Value::Null);
            });
        }
        let sink = DummySink::default();
        let mut cfg = EngineConfig::new(App::Js(bundle_tsx(shell_src)));
        cfg.viewport = Size::new(Points(260.0), Points(600.0));
        cfg.environment.os = nsh_core::platform::Os::MacOs;
        let engine = Engine::start(cfg, || DummyText, sink.clone()).expect("start engine");
        let mut policy = Policy::default();
        let mut declared = nsh_core::access::Capabilities::all();
        declared.host = vec!["layout".to_owned()];
        policy.declared = Some(declared);
        engine.control().load_plugin(
            PluginConfig::new("layout-plugin", bundle_tsx(plugin_src).with_policy(policy))
                .with_host(ch),
        );

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            settle(&engine);
            let seen = layouts.lock().unwrap();
            let top = seen.iter().rfind(|v| v["slot"] == "top").cloned();
            let fill = seen.iter().rfind(|v| v["slot"] == "fill").cloned();
            if let (Some(top), Some(fill)) = (top, fill) {
                assert_eq!(
                    top["bounds"]["size"]["height"].as_f64(),
                    Some(48.0),
                    "top={top}"
                );
                assert_eq!(
                    fill["bounds"]["size"]["width"].as_f64(),
                    Some(260.0),
                    "fill={fill}"
                );
                assert_eq!(
                    fill["bounds"]["size"]["height"].as_f64(),
                    Some(552.0),
                    "fill={fill}"
                );
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "did not receive both slot layouts; seen={:?}, errors={:?}",
                *seen,
                *sink.0.lock().unwrap(),
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    #[test]
    fn only_made_or_detached_nodes_need_a_collection() {
        use super::changes_nodes;
        use nsh_core::Op;

        assert!(changes_nodes(&Op::Create {
            id: 1,
            tag: nsh_core::Tag::View,
        }));
        assert!(changes_nodes(&Op::Remove {
            parent: 1,
            child: 2,
        }));
        assert!(changes_nodes(&Op::DetachSlot { child: 1 }));
        assert!(!changes_nodes(&Op::Insert {
            parent: 1,
            child: 2,
            before: None,
        }));
        assert!(!changes_nodes(&Op::Release { id: 1 }));
        assert!(!changes_nodes(&Op::SetText {
            id: 1,
            text: String::new(),
        }));
    }

    /// A plugin that made or detached nodes is collected when the engine
    /// is idle, every such plugin in turn.
    #[test]
    fn plugins_are_collected_when_idle() {
        let shell_tsx = r#"
import { mount, View } from "nsh";
mount(() => (
  <View>
    <View slotTarget="a" />
    <View slotTarget="b" />
  </View>
));
"#;
        let plugin_tsx = r#"
import { host, mountSlot, signal, Text, View } from "nsh";
const shown = signal(true);
mountSlot("SLOT", () => <View>{shown() && <Text>row</Text>}</View>);
host.on("hide", () => shown.set(false));
"#;
        let sink = DummySink::default();
        let mut cfg = EngineConfig::new(App::Js(bundle_tsx(shell_tsx)));
        cfg.viewport = Size::new(Points(200.0), Points(400.0));
        cfg.environment.os = nsh_core::platform::Os::MacOs;
        let engine = Engine::start(cfg, || DummyText, sink.clone()).expect("engine");
        let monitor = Arc::new(crate::perf::PerfMonitor::new());
        engine.control().set_perf_monitor(Some(monitor.clone()));
        let channels = ["a", "b"].map(|slot| {
            let ch = HostChannel::new();
            let bundle = bundle_tsx(&plugin_tsx.replace("SLOT", slot));
            engine
                .control()
                .load_plugin(PluginConfig::new(slot, bundle).with_host(ch.clone()));
            ch
        });
        let collections = || monitor.snapshot().gc.count;
        // Waits, sending the engine nothing (which would keep it busy),
        // until the collections stop for a while.
        let quiet = || {
            let mut last = collections();
            loop {
                std::thread::sleep(std::time::Duration::from_millis(1500));
                let now = collections();
                if now == last {
                    return now;
                }
                last = now;
            }
        };
        let before = quiet();
        for ch in &channels {
            ch.send("hide", serde_json::Value::Null).unwrap();
        }
        let after = quiet();
        assert!(
            after >= before + 2,
            "collections {before} -> {after}; errors: {:?}",
            sink.0.lock().unwrap()
        );
    }
}
