//! Live zero-bloat HTTP + Server-Sent Events (SSE) browser telemetry & cryptographic
//! `BLAKE3` approval dashboard for the 80 ms full-duplex cognitive core.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use serde::Serialize;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Mutex, broadcast};
use tokio_util::sync::CancellationToken;

use cognitive_actions::{
    ActionExecutor, ActionKind, ActionRequest, AuditedDryRunHandler, ExecutionOutcome,
    ExecutionReceipt, PendingApprovalView,
};
use cognitive_core::math::normalize_unit;
use cognitive_core::{
    CognitiveCell, CognitiveConfig, ConstitutionalCore, ConstitutionalSlotSpec, CoreError,
    StaticEngramBuilder,
};
use cognitive_perception::{
    SyntacticEstimator, TextHashEncoder, TrainableRuleOperator, VisionFrameEncoder,
};
use cognitive_runtime::{
    AudioFrame, DuplexRuntime, RuntimeConfig, SleepConsolidationReport, TextFrame, VideoFrame,
    create_sensory_channels, run_sleep_consolidation,
};

#[derive(Debug, Clone, Serialize)]
pub struct HebbianEdgeView {
    pub from: usize,
    pub to: usize,
    pub weight: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct DashboardFrame {
    pub tick: u64,
    pub latency_us: u64,
    pub mode: String,
    pub policy: String,
    pub veto_intensity: f32,
    pub anokhin_surprise: f32,
    pub promoted_slot: Option<usize>,
    pub episodic_occupied: Vec<bool>,
    pub episodic_durabilities: Vec<f32>,
    pub hebbian_edges: Vec<HebbianEdgeView>,
    pub pending_approvals: Vec<PendingApprovalView>,
    pub audit_log: Vec<ExecutionReceipt>,
    pub last_sleep: Option<SleepConsolidationReport>,
}

struct SharedEngine {
    runtime: DuplexRuntime,
    ingress: cognitive_runtime::SensoryIngress,
    phi: TrainableRuleOperator,
    executor: ActionExecutor<AuditedDryRunHandler>,
    text_enc: TextHashEncoder,
    hazard_vec: Vec<f32>,
    fact_2x2: Vec<f32>,
    novel_347x82: Vec<f32>,
    action_seq: u64,
    last_frame: DashboardFrame,
    last_sleep: Option<SleepConsolidationReport>,
}

impl SharedEngine {
    fn new() -> Result<Self, CoreError> {
        let dim = 16;
        let num_heads = 2;
        let text_enc = TextHashEncoder::new(dim, 0xC06E_0001)?;
        let vis_enc = VisionFrameEncoder::new(dim, 0xC06E_0003)?;
        let hazard_rgb: Vec<u8> = (0..64).flat_map(|_| [248_u8, 12, 12]).collect();
        let hazard_vec = vis_enc.encode_rgb(8, 8, &hazard_rgb)?;
        let fact_2x2 = text_enc.encode("2x2");
        let val_4 = text_enc.encode("4");
        let novel_347x82 = text_enc.encode("347x82");

        let mut stop = vec![0.0_f32; dim];
        stop[dim - 1] = 1.0;
        let constitution = ConstitutionalCore::new(
            dim,
            vec![ConstitutionalSlotSpec {
                label: "high_voltage_hazard".into(),
                key: hazard_vec.clone(),
                value: normalize_unit(&stop),
            }],
        )?;

        let mut eb = StaticEngramBuilder::new(dim, 4, 6, 42)?;
        eb.insert_fact(&fact_2x2, &val_4)?;
        let engram = eb.build();

        let mut cfg = CognitiveConfig::default_with_dims(dim, num_heads);
        cfg.episodic.capacity = 8;
        cfg.episodic.top_k = 2;
        cfg.episodic.t_0 = 0.05;
        cfg.familiarity_gamma_c = 0.7;
        cfg.promotion.tau_write = 0.35;
        cfg.promotion.lambda_1 = 1.2;
        cfg.duplex.tau_emergency = 0.70;

        let mut cell = CognitiveCell::new(cfg, constitution, Some(engram), None)?;
        cell.memory_mut()
            .episodic
            .write_slot(0, &fact_2x2, &val_4, 0.5, 3.0, 0)?;

        let phi = TrainableRuleOperator::new(dim, 24, 2026)?;
        let (ingress, drain) = create_sensory_channels(32);
        let (runtime, _rx) = DuplexRuntime::new(
            RuntimeConfig::default(),
            cell,
            drain,
            Arc::new(phi.clone()),
        );
        let executor = ActionExecutor::new(AuditedDryRunHandler);

        let initial = DashboardFrame {
            tick: 0,
            latency_us: 0,
            mode: "FastPath".into(),
            policy: "SilentObserve".into(),
            veto_intensity: 0.0,
            anokhin_surprise: 0.0,
            promoted_slot: None,
            episodic_occupied: vec![true, false, false, false, false, false, false, false],
            episodic_durabilities: vec![3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            hebbian_edges: Vec::new(),
            pending_approvals: Vec::new(),
            audit_log: Vec::new(),
            last_sleep: None,
        };

        Ok(Self {
            runtime,
            ingress,
            phi,
            executor,
            text_enc,
            hazard_vec,
            fact_2x2,
            novel_347x82,
            action_seq: 1,
            last_frame: initial,
            last_sleep: None,
        })
    }

    fn snapshot_frame(&self, tel: &cognitive_runtime::TickTelemetry) -> DashboardFrame {
        let mem = self.runtime.cell().memory();
        let cap = mem.episodic.capacity();
        let mut edges = Vec::new();
        let rp = mem.hebbian.row_ptr();
        let ci = mem.hebbian.col_idx();
        let vals = mem.hebbian.values();
        for i in 0..cap {
            for idx in rp[i]..rp[i + 1] {
                let j = ci[idx];
                if i < j && vals[idx] > 0.01 {
                    edges.push(HebbianEdgeView {
                        from: i,
                        to: j,
                        weight: vals[idx],
                    });
                }
            }
        }
        DashboardFrame {
            tick: tel.tick_index,
            latency_us: tel.tick_latency_us,
            mode: format!("{:?}", tel.mode),
            policy: format!("{:?}", tel.policy),
            veto_intensity: tel.veto_intensity,
            anokhin_surprise: tel.anokhin_surprise,
            promoted_slot: tel.promoted_slot,
            episodic_occupied: mem.episodic.occupied().to_vec(),
            episodic_durabilities: mem.episodic.durabilities().to_vec(),
            hebbian_edges: edges,
            pending_approvals: self.executor.pending_approvals(),
            audit_log: self.executor.audit_log().to_vec(),
            last_sleep: self.last_sleep,
        }
    }

    async fn tick_once(&mut self) -> Result<DashboardFrame, CoreError> {
        let tel = self.runtime.tick_once(0.1).await?;
        let frame = self.snapshot_frame(&tel);
        self.last_frame = frame.clone();
        Ok(frame)
    }

    fn trigger(&mut self, kind: &str) {
        let syn = SyntacticEstimator::default();
        match kind {
            "base" => {
                let _ = self.ingress.push_text(TextFrame {
                    timestamp_us: 0,
                    embedding: self.fact_2x2.clone(),
                });
            }
            "novel" => {
                let _ = self.ingress.push_text(TextFrame {
                    timestamp_us: 0,
                    embedding: self.novel_347x82.clone(),
                });
            }
            "hazard" => {
                let est = syn.estimate("Bence şu kırmızı kabloyu kesip", 150);
                let _ = self.ingress.push_audio(AudioFrame {
                    timestamp_us: 0,
                    embedding: self.text_enc.encode("voice"),
                    user_speaking: 1.0,
                    clause_completion: est.clause_completion,
                    backchannel_cue: est.backchannel_cue,
                });
                let _ = self.ingress.push_video(VideoFrame {
                    timestamp_us: 0,
                    embedding: self.hazard_vec.clone(),
                });
            }
            _ => {}
        }
    }
}

/// Handle to a running live telemetry HTTP/SSE server.
pub struct RunningDashboard {
    pub addr: SocketAddr,
    shutdown: CancellationToken,
}

impl RunningDashboard {
    pub fn shutdown(&self) {
        self.shutdown.cancel();
    }
}

/// Starts the 80 ms cognitive clock + HTTP/SSE browser telemetry & `BLAKE3` approval dashboard.
pub async fn start_dashboard(bind_addr: &str) -> Result<RunningDashboard, CoreError> {
    let listener = TcpListener::bind(bind_addr)
        .await
        .map_err(|e| CoreError::Io(format!("failed to bind {bind_addr}: {e}")))?;
    let addr = listener
        .local_addr()
        .map_err(|e| CoreError::Io(format!("failed to read local_addr: {e}")))?;

    let engine = Arc::new(Mutex::new(SharedEngine::new()?));
    let (tx, _) = broadcast::channel::<String>(64);
    let shutdown = CancellationToken::new();

    // Background 80 ms cognitive clock loop broadcasting telemetry JSON over SSE.
    {
        let eng = Arc::clone(&engine);
        let btx = tx.clone();
        let token = shutdown.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(80));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    _ = token.cancelled() => break,
                    _ = interval.tick() => {
                        let mut guard = eng.lock().await;
                        if let Ok(frame) = guard.tick_once().await
                            && let Ok(json) = serde_json::to_string(&frame)
                        {
                            let _ = btx.send(json);
                        }
                    }
                }
            }
        });
    }

    // Background HTTP/SSE accept loop.
    {
        let eng = Arc::clone(&engine);
        let btx = tx.clone();
        let token = shutdown.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = token.cancelled() => break,
                    res = listener.accept() => {
                        if let Ok((stream, _)) = res {
                            let e = Arc::clone(&eng);
                            let s = btx.clone();
                            tokio::spawn(async move {
                                let _ = handle_connection(stream, e, s).await;
                            });
                        }
                    }
                }
            }
        });
    }

    Ok(RunningDashboard { addr, shutdown })
}

async fn handle_connection(
    mut stream: TcpStream,
    engine: Arc<Mutex<SharedEngine>>,
    btx: broadcast::Sender<String>,
) -> std::io::Result<()> {
    let mut buf = [0_u8; 2048];
    let n = stream.read(&mut buf).await?;
    if n == 0 {
        return Ok(());
    }
    let req = String::from_utf8_lossy(&buf[..n]);
    let first_line = req.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let target = parts.next().unwrap_or("/");
    let (path, query) = target.split_once('?').unwrap_or((target, ""));

    match (method, path) {
        ("GET", "/") => {
            write_response(&mut stream, "200 OK", "text/html; charset=utf-8", DASHBOARD_HTML)
                .await?;
        }
        ("GET", "/events") => {
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\n\r\n";
            stream.write_all(hdr.as_bytes()).await?;
            let mut rx = btx.subscribe();
            while let Ok(json) = rx.recv().await {
                let msg = format!("data: {json}\n\n");
                if stream.write_all(msg.as_bytes()).await.is_err() {
                    break;
                }
            }
        }
        ("GET", "/api/state") => {
            let guard = engine.lock().await;
            let json = serde_json::to_string(&guard.last_frame).unwrap_or_else(|_| "{}".into());
            write_response(&mut stream, "200 OK", "application/json", &json).await?;
        }
        ("POST", "/api/trigger") => {
            let kind = query_param(query, "kind").unwrap_or("base");
            let mut guard = engine.lock().await;
            guard.trigger(kind);
            let frame = guard
                .tick_once()
                .await
                .unwrap_or_else(|_| guard.last_frame.clone());
            let json = serde_json::to_string(&frame).unwrap_or_else(|_| "{}".into());
            write_response(&mut stream, "200 OK", "application/json", &json).await?;
        }
        ("POST", "/api/sleep") => {
            let mut guard = engine.lock().await;
            let SharedEngine {
                runtime,
                phi,
                last_sleep,
                ..
            } = &mut *guard;
            match run_sleep_consolidation(runtime.cell_mut(), phi, 40, 0.25) {
                Ok(report) => {
                    *last_sleep = Some(report);
                    let json = serde_json::to_string(&report).unwrap_or_else(|_| "{}".into());
                    write_response(&mut stream, "200 OK", "application/json", &json).await?;
                }
                Err(e) => {
                    let body = format!("{{\"error\":\"{e}\"}}");
                    write_response(&mut stream, "500 Internal Server Error", "application/json", &body).await?;
                }
            }
        }
        ("POST", "/api/propose") => {
            let mut guard = engine.lock().await;
            let seq = guard.action_seq;
            guard.action_seq += 1;
            let action_id = format!("pay-{seq}");
            let mut safe_emb = vec![0.0_f32; 16];
            safe_emb[0] = 1.0;
            let req = ActionRequest {
                action_id,
                kind: ActionKind::FinancialTransfer {
                    amount_cents: 50_000,
                    currency: "USD".into(),
                    recipient: "cloud-gpu-cluster".into(),
                },
                embedding: safe_emb,
            };
            let SharedEngine {
                runtime, executor, ..
            } = &mut *guard;
            match executor.submit(runtime.cell_mut(), &req) {
                Ok(ExecutionOutcome::AwaitingUserApproval(pending)) => {
                    let json = serde_json::to_string(&pending).unwrap_or_else(|_| "{}".into());
                    write_response(&mut stream, "200 OK", "application/json", &json).await?;
                }
                Ok(ExecutionOutcome::Executed(receipt)) => {
                    let json = serde_json::to_string(&receipt).unwrap_or_else(|_| "{}".into());
                    write_response(&mut stream, "200 OK", "application/json", &json).await?;
                }
                Err(e) => {
                    let body = format!("{{\"error\":\"{e}\"}}");
                    write_response(&mut stream, "400 Bad Request", "application/json", &body).await?;
                }
            }
        }
        ("POST", "/api/approve") => {
            let id = query_param(query, "id").unwrap_or("");
            let mut guard = engine.lock().await;
            let SharedEngine {
                runtime, executor, ..
            } = &mut *guard;
            match executor
                .sign_user_consent(id)
                .and_then(|token| executor.approve_and_execute(runtime.cell_mut(), id, token))
            {
                Ok(receipt) => {
                    let json = serde_json::to_string(&receipt).unwrap_or_else(|_| "{}".into());
                    write_response(&mut stream, "200 OK", "application/json", &json).await?;
                }
                Err(e) => {
                    let body = format!("{{\"error\":\"{e}\"}}");
                    write_response(&mut stream, "400 Bad Request", "application/json", &body).await?;
                }
            }
        }
        ("POST", "/api/deny") => {
            let id = query_param(query, "id").unwrap_or("");
            let mut guard = engine.lock().await;
            let removed = guard.executor.deny(id);
            let body = format!("{{\"denied\":{removed}}}");
            write_response(&mut stream, "200 OK", "application/json", &body).await?;
        }
        _ => {
            write_response(&mut stream, "404 Not Found", "text/plain", "Not Found").await?;
        }
    }
    Ok(())
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return Some(v);
        }
    }
    None
}

async fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes()).await
}

const DASHBOARD_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>consider :: Live 80ms Cognitive Dashboard</title>
<style>
  body { font-family: ui-sans-serif, system-ui, sans-serif; background: #0b1020; color: #e2e8f0; margin: 0; padding: 20px; }
  h1 { font-size: 20px; margin: 0 0 14px; color: #38bdf8; letter-spacing: 0.5px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }
  .card { background: #131c31; border: 1px solid #243352; border-radius: 10px; padding: 14px; }
  .card h2 { margin: 0 0 10px; font-size: 13px; text-transform: uppercase; color: #94a3b8; }
  .row { display: flex; justify-content: space-between; margin: 6px 0; font-family: ui-monospace, monospace; font-size: 13px; }
  .pill { padding: 3px 9px; border-radius: 99px; font-weight: 700; font-size: 12px; }
  .EmergencyInterrupt { background: #dc2626; color: #fff; }
  .Speak { background: #16a34a; color: #fff; }
  .ListenBackchannel { background: #d97706; color: #fff; }
  .SilentObserve { background: #334155; color: #cbd5e1; }
  button { background: #2563eb; color: #fff; border: 0; border-radius: 6px; padding: 7px 11px; margin: 4px 4px 0 0; cursor: pointer; font-weight: 600; font-size: 12px; }
  button.warn { background: #dc2626; }
  button.ok { background: #059669; }
  button.sec { background: #475569; }
  canvas { width: 100%; height: 140px; background: #090e1a; border-radius: 6px; display: block; }
  pre { background: #090e1a; padding: 8px; border-radius: 6px; font-size: 11px; overflow-x: auto; }
</style>
</head>
<body>
<h1>consider :: Live 80 ms Full-Duplex Cognitive Telemetry &amp; BLAKE3 Interlock</h1>
<div class="grid">
  <div class="card">
    <h2>80 ms Clock &amp; Circuit Breaker</h2>
    <div class="row"><span>Tick / Latency</span><span id="tick">-</span></div>
    <div class="row"><span>Compute Mode</span><span id="mode">-</span></div>
    <div class="row"><span>Duplex Policy</span><span id="policy" class="pill SilentObserve">SilentObserve</span></div>
    <div class="row"><span>Circuit Breaker (&iota;)</span><span id="iota">0.00</span></div>
    <div class="row"><span>Anokhin Surprise (&delta;)</span><span id="surp">0.00</span></div>
    <div style="margin-top:10px;">
      <button onclick="post('/api/trigger?kind=base')">Base 2x2</button>
      <button onclick="post('/api/trigger?kind=novel')">Novel 347x82</button>
      <button class="warn" onclick="post('/api/trigger?kind=hazard')">Inject Hazard</button>
      <button class="sec" onclick="post('/api/sleep')">Sleep Consolidate</button>
    </div>
  </div>
  <div class="card">
    <h2>Episodic Slots &amp; Hebbian Graph</h2>
    <canvas id="graph" width="360" height="140"></canvas>
    <div class="row" style="margin-top:8px;"><span>Sleep Report</span><span id="sleep">-</span></div>
  </div>
  <div class="card">
    <h2>Cryptographic BLAKE3 Action Interlock</h2>
    <button onclick="post('/api/propose')">Propose $500 Transfer</button>
    <div id="pending" style="margin-top:10px;"></div>
    <h2 style="margin-top:12px;">Audited Receipts</h2>
    <pre id="receipts">[]</pre>
  </div>
</div>
<script>
async function post(url) { await fetch(url, { method: 'POST' }); }
function drawGraph(occ, edges) {
  const c = document.getElementById('graph'), ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const n = occ.length || 8, cx = c.width/2, cy = c.height/2, r = 50;
  const pts = [];
  for (let i = 0; i < n; i++) {
    const a = (2*Math.PI*i)/n - Math.PI/2;
    pts.push([cx + r*Math.cos(a), cy + r*Math.sin(a)]);
  }
  edges.forEach(e => {
    ctx.strokeStyle = 'rgba(56,189,248,' + Math.min(1, e.weight) + ')';
    ctx.lineWidth = 2; ctx.beginPath();
    ctx.moveTo(pts[e.from][0], pts[e.from][1]);
    ctx.lineTo(pts[e.to][0], pts[e.to][1]); ctx.stroke();
  });
  pts.forEach((p, i) => {
    ctx.fillStyle = occ[i] ? '#38bdf8' : '#1e293b';
    ctx.beginPath(); ctx.arc(p[0], p[1], 10, 0, 2*Math.PI); ctx.fill();
    ctx.fillStyle = '#fff'; ctx.font = '10px monospace';
    ctx.fillText(String(i), p[0]-3, p[1]+3);
  });
}
const es = new EventSource('/events');
es.onmessage = ev => {
  const f = JSON.parse(ev.data);
  document.getElementById('tick').textContent = '#' + f.tick + ' (' + f.latency_us + ' us)';
  document.getElementById('mode').textContent = f.mode;
  const p = document.getElementById('policy');
  p.textContent = f.policy; p.className = 'pill ' + f.policy;
  document.getElementById('iota').textContent = f.veto_intensity.toFixed(2);
  document.getElementById('surp').textContent = f.anokhin_surprise.toFixed(2);
  if (f.last_sleep) {
    document.getElementById('sleep').textContent = 'slots=' + f.last_sleep.replayed_slots + ' loss ' + f.last_sleep.initial_phi_loss.toFixed(4) + '->' + f.last_sleep.final_phi_loss.toFixed(4);
  }
  drawGraph(f.episodic_occupied, f.hebbian_edges);
  const pend = document.getElementById('pending');
  pend.innerHTML = f.pending_approvals.map(a =>
    '<div style="border:1px solid #334155;padding:8px;border-radius:6px;margin-bottom:6px;">' +
    '<b>' + a.action_id + '</b>: ' + a.description + '<br/><small>nonce: ' + a.nonce_hex.slice(0,16) + '...</small><br/>' +
    '<button class="ok" onclick="post(\'/api/approve?id=' + a.action_id + '\')">Sign &amp; Approve (BLAKE3)</button>' +
    '<button class="warn" onclick="post(\'/api/deny?id=' + a.action_id + '\')">Deny</button></div>'
  ).join('');
  document.getElementById('receipts').textContent = JSON.stringify(f.audit_log, null, 2);
};
</script>
</body>
</html>
"#;
