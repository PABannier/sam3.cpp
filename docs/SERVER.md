# sam3-server

HTTP server in the style of llama-server for sam3.cpp (modeled after llama.cpp's
`llama-server`). Build: `cmake --build build --target sam3-server`. Dependencies:
cpp-httplib and nlohmann/json (vendored single-header files in
`examples/sam3-server/`), ffmpeg/ffprobe for video (frame decoding via
`popen ffmpeg`).

## Getting started

```bash
./build/examples/sam3-server -m sam3-f16 --models-dir models \
    --host 0.0.0.0 --port 8080 --threads 32 --gpu --slots 2
```

| Flag | Description |
|---|---|
| `-m, --model NAME` | model file or a name in `--models-dir` (`.ggml` is appended) |
| `--models-dir DIR` | models directory |
| `--host HOST` | interface (default `127.0.0.1`) |
| `--port PORT` | port (default `8080`) |
| `-t, --threads N` | CPU threads |
| `--gpu` / `--nogpu` | use the GPU (CUDA/HIP/Metal) |
| `--gpu-device N` | device index |
| `--encode-img-size N` | override the input image resolution |
| `--slots N` | number of parallel slots |
| `--session-ttl SEC` | evict idle tracker sessions after N s (default `300`) |
| `--video-ttl SEC` | evict idle uploaded videos after N s (default `600`) |
| `--job-ttl SEC` | drop finished job results after N s (default `600`) |
| `--max-sessions N` | cap on concurrent tracking sessions (default `8`, `503` beyond) |
| `--video-dir DIR` | directory for uploaded/downloaded videos (default: a fresh private `mkdtemp` dir) |
| `--allow-local-paths` | allow `image_path` / local file paths in `/video/open` on non-loopback binds |
| `--score-threshold F` | default detection score threshold (default `0.5`) |
| `--nms-threshold F` | default NMS IoU threshold (default `0.1`) |
| `--mask-min-area N` | cleanup: remove mask fragments ≤ N px (default `64`, `0` = off) |
| `--mask-fill-hole-area N` | cleanup: fill enclosed holes ≤ N px (default `2048`, `0` = off) |
| `--no-webui` | disable the web UI |

## Detection and tracking parameters

| Parameter | Default | CLI | Request body | Applies to | Meaning |
|---|---|---|---|---|---|
| `score_threshold` | `0.5` | `--score-threshold` | `/detect`, `/video/track` | PCS detection | minimum DETR detection score |
| `nms_threshold` | `0.1` | `--nms-threshold` | `/detect`, `/video/track` | PCS detection | IoU threshold for suppressing overlapping boxes (NMS) |
| `assoc_iou_threshold` | `0.1` | — | `/video/track` | video tracking | IoU threshold for associating tracks with detections |
| `hotstart_delay` | `0` (in the video endpoint) | — | `/video/track` | video tracking | frames before detection starts |
| `max_keep_alive` | `100` | — | `/video/track` | video tracking | track lifetime in frames without a detection |
| `recondition_every` | `16` | — | `/video/track` | video tracking | track reconditioning period |
| `fill_hole_area` | `16` | — | `/video/track` | video tracking | minimum hole area in the mask |

Priority for `/detect` and `/video/track`: the value from the request body, if
present, otherwise the server default (CLI flag). `sam3_pcs_params`/
`sam3_video_params` and the web UI use the same fields.

> **Lesson from case4 (three people standing close together):** with
> `nms_threshold=0.1` (the default) the boxes of densely packed objects
> suppress each other — the model only detects the outer ones and the middle
> person (score 0.92) is lost. For scenes with overlapping boxes, set
> `nms_threshold ≥ 0.5` in the request, the CLI flag, or the "nms" field of
> the web UI.

## Endpoints

### General
- `GET /health` — status: `{status, model, visual_only, backend, slots, slots_busy}`.
- `GET /models` — list of `*.ggml` files in `--models-dir` (scanned from the directory).
- `POST /model/load` — hot-swap the model: `{"model": "sam3-f16"}` (a name from
  `--models-dir` without `.ggml`, or a path). Waits for all slots to become free,
  loads the model and recreates slot states. Refused (`409`) while any tracking
  session is alive — close the sessions or wait for `--session-ttl`. Response:
  `{model, visual_only, backend}`; on error the previous model stays active.
- `GET /` — web UI (canvas: points/box, mask overlay, video player).

### Images
- `POST /segment` — PVS segmentation. Body: `{image_path | image_base64, points:[{x,y,label:1|-1}], box:{x0,y0,x1,y1}, multimask}`.
  Response: `{masks:[{width,height,iou_score,obj_score,instance_id,mask_base64}], time_ms}`.
- `POST /detect` — PCS detection (SAM3 only, not SAM2/visual-only). Body:
  `{image_path | image_base64, text_prompt, exemplars:[{box:{x0,y0,x1,y1}, label:"pos"|"neg"}], score_threshold, nms_threshold}`.
  Response: `{detections:[{box,score,iou_score,instance_id,mask}], time_ms}`.

### Mask cleanup
`/detect` and `/segment` support opt-in post-processing of the binary masks:
`"cleanup": true` in the request body. It runs after inference; the response
already contains the cleaned masks:
- foreground fragments with area ≤ `min_area` are removed (speckles/detached points);
- enclosed holes with area ≤ `fill_hole_area` are filled (BFS; holes touching the
  image border are left alone).

Thresholds: `"min_area"`/`"fill_hole_area"` in the body (priority) → CLI defaults
`--mask-min-area` (64) / `--mask-fill-hole-area` (2048); `0` disables the stage.
The web UI has a "cleanup mask" checkbox (thresholds come from the server).

Example: `{"image_path": "frame.png", "text_prompt": "woman", "cleanup": true,
"min_area": 64, "fill_hole_area": 2048}`. A too-large `min_area` can remove real
parts of an object (e.g. a person standing alone — a fragment of thousands of
pixels), and `fill_hole_area` can fill meaningful holes; tune the thresholds for
the scene.

### Tracking (frame-by-frame images)
- `POST /track/new` — create a session → `{id}`.
- `POST /track/instances` — `{id, image_path|image_base64, points, box, multimask}` → `{instance_id}`.
- `POST /track/frame` — `{id, image_path|image_base64}` → `{frame_index, detections}`.
- `POST /track/reset` — `{id}`.

### Video
- `POST /video/upload` — multipart field `file` → `{video_id, width, height, n_frames, fps}`.
  The file is stored under `--video-dir` (default: a fresh private `mkdtemp`
  directory) as `<video_id>.bin` — the client filename is never used for the
  on-disk name.
- `POST /video/open` — `{url}`: http(s) (downloaded into the videos dir),
  a local file path, or `rtsp://`/`rtmp://`/`udp://` (ffmpeg reads the stream
  directly). Response: `{video_id, width, height, n_frames, fps, live}`
  (`live=true` for streams).
- `GET /video/info?video_id=` — metadata.
- `GET /video/frame?video_id=&frame=N` — the frame as PNG.
- `POST /video/track` — track across the whole video: `{video_id, points, box, text_prompt, max_frames}`
  or multi-instance: `{video_id, instances: [{points, box}, ...], text_prompt?, max_frames}` —
  each element of `instances` becomes a separate tracking instance (its own mask
  and instance_id per frame); `text_prompt` (SAM3) additionally enables PCS
  detection on every frame with automatic association of new objects by
  `assoc_iou_threshold`. A text-only body (no points/box) seeds objects purely
  from PCS detection. Response: `{video_id, frames: [{index, detections:
  [{box, score, iou_score, instance_id, mask}]}], time_ms}`; frame progress goes
  to the server's stderr log.
  For live streams `max_frames` is required (frames are indexed in read order).

`mask_base64` — base64 of the **raw** bytes of the binary mask (0/255), size
`width*height`, mask at the original image resolution.

## Examples

```bash
# health
curl http://127.0.0.1:8080/health

# segmentation from a file
curl -s -X POST http://127.0.0.1:8080/segment -H 'Content-Type: application/json' \
  -d '{"image_path":"/path/frame.png","points":[{"x":315,"y":250}]}'

# text detection + exemplar box
curl -s -X POST http://127.0.0.1:8080/detect -H 'Content-Type: application/json' \
  -d '{"image_path":"/path/frame.png","text_prompt":"a cat",
       "exemplars":[{"box":{"x0":200,"y0":100,"x1":400,"y1":300},"label":"pos"}]}'

# video: upload + track
curl -s -F 'file=@video.mp4' http://127.0.0.1:8080/video/upload
curl -s -X POST http://127.0.0.1:8080/video/track -H 'Content-Type: application/json' \
  -d '{"video_id":"v1","points":[{"x":315,"y":250}],"max_frames":10}'

# video: stream
curl -s -X POST http://127.0.0.1:8080/video/open -H 'Content-Type: application/json' \
  -d '{"url":"rtsp://cam.local/stream1"}'
```

```python
import base64, json, urllib.request

def post(path, body):
    req = urllib.request.Request(
        f"http://127.0.0.1:8080{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))

r = post("/segment", {
    "image_path": "/path/frame.png",
    "points": [{"x": 315, "y": 250, "label": 1}],
})
mask = base64.b64decode(r["masks"][0]["mask_base64"])  # bytes, 0/255
w, h = r["masks"][0]["width"], r["masks"][0]["height"]
```

## Limitations

- One slot = one `sam3_state` (ViT encoder ~2500 nodes) — parallelism is bounded
  by the number of slots and memory (SAM3 f16 on GPU: ~1.7GB weights + activations).
- q4_1 quantization is supported by the current ggml base on both CPU and GPU.
- For live streams the ffmpeg decoder reads frames sequentially; "seconds"
  correspond to `frame / fps`, frame-accurate seek is unstable.
- The web UI uses fetch on the same origin (same-origin, CORS not required).
