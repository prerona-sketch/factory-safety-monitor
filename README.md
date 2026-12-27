# Factory Safety Monitor

A prototype that flags PPE violations and fall candidates in construction video, then has a person review them.

## What it does
- **PPE detection:** YOLO (`best_new_split.pt`) with ByteTrack tracking.
- **Fall detection:** ResNet18 features and an LSTM on full-frame, 16-frame windows.
- **Incidents:** repeated detections are grouped into single records.
- **Review:** a LangGraph step records approve or reject for each incident.
- **Dashboard:** Streamlit, with replayed video, incident table, review status and repeat hazards (3 or more of one type, not rejected).

## Run
The dashboard needs `outputs/integration/incidents.csv` and `integrated_h264.mp4`.

```
pip install streamlit pandas langgraph
python -m streamlit run app.py
```

To rebuild the incidents (**this erases earlier reviews**):

```
python incidents.py
python add_ppe.py
```

## Results

**Model tests**
- PPE model: precision 0.864, recall 0.682, mAP50 0.732, mAP50-95 0.525.
- Fall model: accuracy and F1 of 1.00 on 11 held-out URFD videos. This is a very small test set.

**Manual review on one construction video**

| Type | Approved | Rejected |
|---|---|---|
| fall_candidate | 0 | 5 |
| no_gloves | 3 | 0 |
| no_helmet | 0 | 2 |

All fall alerts on this video were false alarms. The fall model is **not reliable** on construction footage.

## Limitations
- Falls are predicted from the whole frame, not per worker.
- Camera zones are not implemented.
- The dashboard replays a processed video. There is no live camera feed.
- PPE violations seen in fewer than 5 frames are dropped, which may hide real ones.
- The review counts cover reported incidents only. Missed violations and falls were not measured.
- Track IDs are temporary and do not identify workers.
- The URFD dataset is understood to be non-commercial. Check its licence before commercial use.

## Future work
Per-worker fall detection, training with normal construction activity, camera zones and testing on more videos.

Videos, datasets and model weights are not included in this repository.

## Evaluation
- PPE test set (150 images): mAP50 0.732; per-class scores are in `ppe_test_results.csv`.
- Weak recall: no_goggle 0.27, no_helmet 0.41, no_vest 0.53, no_gloves 0.53.
- Speed: 10.5 FPS on a Ryzen 7 5700U CPU (models only, excludes video reading and drawing).
- Tests: `python -m pytest test_pipeline.py`
- Model weights (`best_new_split.pt` and the LSTM checkpoint) are needed to run detection.

## Retraining experiment (rejected)
Fine-tuned the fall LSTM with normal construction clips. The old model is still in use.
- Construction video false fall windows: 24/71 before, 0/71 after.
- GMDCSA-24 falls detected: 48/79 before, 5/79 after.
- GMDCSA-24 false alarms: 41/81 before, 13/81 after.
- Real construction-site falls were not tested.
- Dataset: GMDCSA-24 by Ekram Alam (CC BY 4.0).
