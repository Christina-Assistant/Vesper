//! Server-sent events plumbing shared by the OpenAI and Anthropic streaming endpoints.

use std::convert::Infallible;

use axum::{
    body::Body,
    http::{header, HeaderValue},
    response::Response,
};
use bytes::Bytes;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::protocol::ToolCall;
use crate::tool_parse::ToolStreamSplitter;
use crate::worker::{FrameReceiver, WorkerError, WorkerFrame};

/// Sending half of an SSE response body. Sends fail (return `false`) once the client has
/// disconnected.
#[derive(Clone)]
pub struct SseSender {
    sender: mpsc::UnboundedSender<Result<Bytes, Infallible>>,
}

impl SseSender {
    /// `event: <name>` (if any) followed by `data: <json>`.
    pub fn event(&self, name: Option<&str>, payload: &Value) -> bool {
        let data = payload.to_string();
        let frame = match name {
            Some(name) => format!("event: {name}\ndata: {data}\n\n"),
            None => format!("data: {data}\n\n"),
        };
        self.raw(frame)
    }

    pub fn raw(&self, frame: String) -> bool {
        self.sender.send(Ok(Bytes::from(frame))).is_ok()
    }

    /// Resolves when the client has gone away.
    pub async fn closed(&self) {
        self.sender.closed().await
    }
}

/// Creates an SSE response and the sender feeding its body.
pub fn sse_channel() -> (SseSender, Response) {
    let (sender, receiver) = mpsc::unbounded_channel();
    let mut response = Response::new(Body::from_stream(UnboundedReceiverStream::new(receiver)));
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    // Disables response buffering in nginx-style reverse proxies.
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    (SseSender { sender }, response)
}

/// Waits for the worker's `start` frame and returns the prompt token count.
///
/// Streaming handlers call this before sending response headers, so failures that happen
/// before generation starts (queue full, worker restarting, prompt rejected by the chat
/// template) are reported as ordinary HTTP errors instead of mid-stream error events.
pub async fn await_start(frames: &mut FrameReceiver) -> Result<u32, WorkerError> {
    match frames.recv().await {
        Some(Ok(WorkerFrame::Start { input_tokens })) => Ok(input_tokens),
        Some(Ok(_)) => Err(WorkerError::Failed(
            "the worker did not send a start frame".to_owned(),
        )),
        Some(Err(error)) => Err(error),
        None => Err(WorkerError::Failed("the request was dropped".to_owned())),
    }
}

pub enum GenEvent {
    /// Text that can be shown now.
    Text(String),
    /// Generation finished: remaining text (held back while it might have been a tool
    /// call), parsed tool calls and the completion token count.
    Finish {
        tail: String,
        calls: Vec<ToolCall>,
        completion_tokens: u32,
    },
    Error(WorkerError),
}

/// Pumps worker frames (after [`await_start`]) through a [`ToolStreamSplitter`] into
/// `emit`. Stops when `emit` returns `false` or the client disconnects; dropping `frames`
/// then cancels the generation in the worker.
pub async fn drive_generation(
    mut frames: FrameReceiver,
    tools_enabled: bool,
    client: &SseSender,
    mut emit: impl FnMut(GenEvent) -> bool,
) {
    let mut splitter = ToolStreamSplitter::new(tools_enabled);
    loop {
        let frame = tokio::select! {
            frame = frames.recv() => frame,
            _ = client.closed() => return,
        };
        let keep_going = match frame {
            Some(Ok(WorkerFrame::Start { .. })) => true,
            Some(Ok(WorkerFrame::Delta(text))) => {
                let visible = splitter.push(&text);
                visible.is_empty() || emit(GenEvent::Text(visible))
            }
            Some(Ok(WorkerFrame::Done { completion_tokens })) => {
                let (tail, calls) = splitter.finish();
                emit(GenEvent::Finish {
                    tail,
                    calls,
                    completion_tokens,
                });
                return;
            }
            Some(Err(error)) => {
                eprintln!("Model worker error: {error}");
                emit(GenEvent::Error(error));
                return;
            }
            None => {
                emit(GenEvent::Error(WorkerError::Failed(
                    "the request was dropped".to_owned(),
                )));
                return;
            }
        };
        if !keep_going {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;
    use serde_json::json;

    #[tokio::test]
    async fn drive_generation_streams_text_and_resolves_tool_calls() {
        let (frames_tx, mut frames) = mpsc::unbounded_channel();
        for frame in [
            WorkerFrame::Start { input_tokens: 3 },
            WorkerFrame::Delta("先说明。".to_owned()),
            WorkerFrame::Delta("<tool_".to_owned()),
            WorkerFrame::Delta("call>{\"name\": \"now\", \"arguments\": {}}</tool_call>".to_owned()),
            WorkerFrame::Done { completion_tokens: 9 },
        ] {
            frames_tx.send(Ok(frame)).unwrap();
        }
        assert_eq!(await_start(&mut frames).await.unwrap(), 3);

        let (client, response) = sse_channel();
        let mut texts = Vec::new();
        let mut finish = None;
        drive_generation(frames, true, &client, |event| {
            match event {
                GenEvent::Text(text) => texts.push(text),
                GenEvent::Finish {
                    tail,
                    calls,
                    completion_tokens,
                } => finish = Some((tail, calls, completion_tokens)),
                GenEvent::Error(error) => panic!("unexpected error {error}"),
            }
            true
        })
        .await;
        assert_eq!(texts.concat(), "先说明。");
        let (tail, calls, completion_tokens) = finish.unwrap();
        assert!(tail.is_empty());
        assert_eq!(calls[0].function.name, "now");
        assert_eq!(completion_tokens, 9);
        drop(response);
    }

    #[tokio::test]
    async fn sse_frames_are_formatted() {
        let (client, response) = sse_channel();
        assert!(client.event(Some("ping"), &json!({"a": 1})));
        assert!(client.event(None, &json!({"b": 2})));
        assert!(client.raw("data: [DONE]\n\n".to_owned()));
        drop(client);
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/event-stream; charset=utf-8"
        );
        let body = to_bytes(response.into_body(), 1024).await.unwrap();
        assert_eq!(
            std::str::from_utf8(&body).unwrap(),
            "event: ping\ndata: {\"a\":1}\n\ndata: {\"b\":2}\n\ndata: [DONE]\n\n"
        );
    }

    #[tokio::test]
    async fn await_start_reports_early_errors() {
        let (frames_tx, mut frames) = mpsc::unbounded_channel();
        frames_tx.send(Err(WorkerError::Busy)).unwrap();
        assert_eq!(await_start(&mut frames).await.unwrap_err(), WorkerError::Busy);
        drop(frames_tx);
        assert!(matches!(
            await_start(&mut frames).await.unwrap_err(),
            WorkerError::Failed(_)
        ));
    }
}
