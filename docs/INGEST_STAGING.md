# Resumable ingestion staging

Enable on the volume-backed ingester (`APP_MODE=ingester`) with a dedicated
`RAG_STAGING_TOKEN` delivered through the approved secret store. Use a distinct
secret from the writer credentials. The process must use one worker with this
volume, as it does for embedded Qdrant. The shared ACP queue carries item IDs
and file manifests. Keep upload credentials in the uploader's secret storage.

1. With the staging bearer, send `POST /upload/staging/init` with
   `queue_item_id`, `filename`, `size`, and the full-file `sha256`. The response
   includes an upload ID, a session-scoped bearer, expiry, and chunk size
   (8 MiB by default). Keep the ID and bearer until the file is sealed.
2. With the session bearer, send each fixed-size chunk as the raw request body
   to `PUT /upload/staging/{id}/chunks/{index}`. Indexes start at zero. Pass
   the chunk's SHA-256 in `X-Chunk-SHA256`. The last chunk may be shorter.
   After an interruption or uncertain response, call `GET /upload/staging/{id}`
   and send only indexes absent from `received_indexes`.
3. With the session bearer, call `POST /upload/staging/{id}/seal`. This verifies
   the whole-file hash and atomically exposes the local assembly. A repeated
   seal is safe. Once `staged` is true, record the upload ID and hash on the
   queue item. Queue updates are made by the contributor or queue client.
4. RAGLoader calls `POST /upload/staging/{id}/ingest` with its writer
   `RAG_API_TOKEN` and a JSON object with optional `source_url` and `metadata`.
   The normal ingester reads the local file and returns its catalog result.
   Record the result in the queue, then verify publication using the reader's
   release watermark.

With the standard `RAG_DATA_ROOT=/data/rag`, assembly and progress live under `/data/rag/staging/uploads/`. The
server keeps chunks across process restarts and drops the parts after sealing.
During assembly, provision room for both the parts and the output. Sessions
expire according to `RAG_UPLOAD_TTL_SECONDS` as resolved by the upload config.
Expired sessions are swept on startup and at each staging init.
Staging init returns 429 once live sessions reach `RAG_STAGING_MAX_SESSIONS`
(default 100) or their declared sizes would pass `RAG_STAGING_QUOTA_BYTES`
(default 2 GiB); space is freed only when a session expires. A sealed file stays available until its
session expires so RAGLoader can retry without a network upload. Chunk requests
can wake the serverless ingester. The uploader should retry transient failures
with backoff and refresh progress after waking.
