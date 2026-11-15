//! Isolated loopback-only native OCR parity/benchmark candidate.
//! Not a production server: one worker, no batching/cache/SSE/tool calling.
use anyhow::{bail, Context, Result};
use axum::{
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use rmlx_mlx::Device;
use rmlx_models::paddleocr_vl::PaddleOcr;
use serde_json::{json, Value};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};
struct Job {
    image: Vec<u8>,
    max: usize,
    reply: tokio::sync::oneshot::Sender<Result<Value, String>>,
}
#[derive(Clone)]
struct App {
    tx: std::sync::mpsc::SyncSender<Job>,
}
#[tokio::main]
async fn main() -> Result<()> {
    let dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .context("usage: paddleocr_candidate MODEL_DIR [PORT]")?,
    );
    let port: u16 = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "18517".into())
        .parse()?;
    if port < 1024 || port == 8086 {
        bail!("candidate requires a separate unprivileged port");
    }
    let _claim = rmlx_server::claim::try_claim()?;
    let (tx, rx) = std::sync::mpsc::sync_channel::<Job>(4);
    let (ready, wait) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        let start = Instant::now();
        let model = match PaddleOcr::load(&dir) {
            Ok(m) => m,
            Err(e) => {
                let _ = ready.send(Err(e.to_string()));
                return;
            }
        };
        let _ = ready.send(Ok(start.elapsed().as_secs_f64()));
        while let Ok(job) = rx.recv() {
            let res=model.ocr(&job.image,job.max,Device::Gpu).map(|out|json!({
                "id":"native-ocr-candidate","object":"chat.completion","model":"senocr-rmlx-candidate",
                "choices":[{"index":0,"message":{"role":"assistant","content":out.text},"finish_reason":if out.stopped{"stop"}else{"length"}}],
                "usage":{"prompt_tokens":out.prompt_tokens,"completion_tokens":out.tokens.len(),"total_tokens":out.prompt_tokens+out.tokens.len()},
                "native_timings_seconds":out.timings,"native_token_ids":out.tokens,
                "mlx_active_bytes":rmlx_mlx::mlx_active_memory_bytes(),"mlx_peak_bytes":rmlx_mlx::mlx_peak_memory_bytes()
            })).map_err(|e|e.to_string());
            let _ = job.reply.send(res);
        }
    });
    let load = wait.await?.map_err(anyhow::Error::msg)?;
    // Operator-facing startup output is confined to this example's main.
    tracing::info!(
        load_seconds = load,
        port,
        "native PaddleOCR candidate ready"
    );
    let app=Router::new().route("/health",get(||async{Json(json!({"status":"ok","backend":"native-rmlx-experimental","batching":false}))}))
        .route("/v1/models",get(||async{Json(json!({"object":"list","data":[{"id":"senocr-rmlx-candidate","object":"model"}]}))}))
        .route("/v1/chat/completions",post(chat)).layer(DefaultBodyLimit::max(16*1024*1024)).with_state(App{tx});
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port)).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
async fn chat(
    State(app): State<App>,
    Json(v): Json<Value>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let bad = |s: &str| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":{"message":s}})),
        )
    };
    if v.get("model").and_then(Value::as_str) != Some("senocr-rmlx-candidate") {
        return Err(bad("unknown candidate model"));
    }
    if v.get("stream").and_then(Value::as_bool).unwrap_or(false) {
        return Err(bad("SSE not implemented in isolated candidate"));
    }
    if v.get("temperature").and_then(Value::as_f64).unwrap_or(0.0) != 0.0 {
        return Err(bad("candidate is greedy only"));
    }
    let max = v.get("max_tokens").and_then(Value::as_u64).unwrap_or(1024) as usize;
    if max == 0 || max > 1024 {
        return Err(bad("max_tokens must be 1..1024"));
    }
    let messages = v
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| bad("messages missing"))?;
    if messages.len() != 1 {
        return Err(bad("candidate accepts one user message only"));
    }
    let msg = messages.first().ok_or_else(|| bad("message missing"))?;
    if msg.get("role").and_then(Value::as_str) != Some("user") {
        return Err(bad("candidate accepts a user message"));
    }
    let content = msg
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| bad("content array missing"))?;
    let images: Vec<_> = content
        .iter()
        .filter(|x| x.get("type").and_then(Value::as_str) == Some("image_url"))
        .collect();
    let texts: Vec<_> = content
        .iter()
        .filter(|x| x.get("type").and_then(Value::as_str) == Some("text"))
        .collect();
    if images.len() != 1
        || texts.len() != 1
        || content.len() != 2
        || texts
            .first()
            .and_then(|x| x.get("text"))
            .and_then(Value::as_str)
            != Some("OCR:")
    {
        return Err(bad("candidate requires one image and exact OCR: prompt"));
    }
    let url = images
        .first()
        .and_then(|x| x.get("image_url"))
        .and_then(|x| x.get("url"))
        .and_then(Value::as_str)
        .ok_or_else(|| bad("image URL missing"))?;
    if !url.starts_with("data:image/") {
        return Err(bad(
            "candidate accepts inline images only (no file/network fetch)",
        ));
    }
    let image =
        rmlx_server::image_io::load_image(url, Duration::from_secs(1)).map_err(|s| bad(&s))?;
    let (reply, rx) = tokio::sync::oneshot::channel();
    app.tx.try_send(Job { image, max, reply }).map_err(|_| {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error":{"message":"candidate worker busy or stopped"}})),
        )
    })?;
    rx.await
        .map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error":{"message":"candidate worker stopped"}})),
            )
        })?
        .map(Json)
        .map_err(|s| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error":{"message":s}})),
            )
        })
}
