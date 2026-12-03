# Samples

| File | Content |
|---|---|
| `abbey_road_25s.mp4` | 25 s of the Abbey Road zebra crossing in London at night (1280×720, 30 FPS, no audio): pedestrians, cars, vans and a bus. |

## Usage

```bash
proximity-alert -i samples/abbey_road_25s.mp4 -o outputs/abbey_road.mp4 --model weights/yolo26m.pt --frame-step 2
```

## Source capture

[`source/abbey_road_night_60s.mp4`](source/abbey_road_night_60s.mp4) is the original 60 s capture (1920×1080, 30 FPS, no audio) of the Abbey Road
crossing live webcam at night. `abbey_road_25s.mp4` is 25 s from 30 s of that capture, cut with:

```bash
cd samples
ffmpeg -ss 30 -i source/abbey_road_night_60s.mp4 -t 25 -an -vf scale=1280:720 -c:v libx264 -crf 18 abbey_road_25s.mp4
```

## Source

Captured from the public Abbey Road crossing live webcam on YouTube: https://www.youtube.com/watch?v=zMCea32gpmg

People appear in a public space. The clip is included only to demonstrate the tool; if you appear in it and want it
removed, please open an issue.
