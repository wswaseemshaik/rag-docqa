# Fire Detection System — Operating Specification

## Overview

The system monitors live RTSP camera streams for fire and smoke using a fine-tuned YOLOv8 model. Detections above the configured confidence threshold trigger an alert; alerts are delivered via webhook, Telegram, and email.

## Confidence Thresholds

The default detection confidence threshold is 0.45. When tuning for a new site, operators may raise this to 0.60 to reduce false positives at the cost of recall. Below 0.30 the system is considered unstable and will refuse to start.

When confidence drops below 0.30, the system falls back to the previous stable threshold stored in `data/last_known_good.json`. This prevents a silent degradation from affecting production monitoring.

## Debounce and Cooldown

An alert fires only after three consecutive frames exceed the threshold (debounce = 3). After an alert fires, no further alerts for the same source may fire for 30 seconds (cooldown = 30s). These values are tunable in the Settings page and apply live without a restart.

## Supported Sources

The system accepts RTSP (TCP, 5-second socket timeout), RTMP, HTTP MJPEG, HTTP HLS, webcam indices, local video files, and whole folders of local videos. For RTSP, dead streams reconnect automatically.

## False Positive Causes

Common sources of false positives include:
  - Steam from cooking equipment
  - Headlights at dusk or dawn
  - Sunsets reflected in glass or water
  - Welding sparks

For sites where any of these are common, the recommended approach is to collect 200-500 examples from that site and fine-tune the base model.

## Alert Payload

Alerts contain: unique id, ISO timestamp, source id and name, detection labels, maximum confidence, per-detection bounding boxes, path to the saved snapshot image, and path to the saved MP4 clip (pre-roll + event + post-roll).
