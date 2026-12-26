# EV Charging VR Simulation: EEG, Eye-Tracking and AI Assistant Behaviour

Multimodal biosignal capture, preprocessing, modelling, and prediction pipeline from an M.Sc. thesis study of decision-making in virtual reality.

Participants completed a 15-station electric vehicle route in VR, choosing between charging kiosks with real or deceptive coupons while a RAG-based AI assistant was available. EEG, eye-tracking, PPG, physical driving controls, and interaction telemetry were captured on a shared VR Unix-millisecond clock.

## Research Question

Can brain, gaze, and interaction signals predict risky choices and whether a person uses or follows AI advice in a realistic VR decision task?

## Dataset and Capture

| Stream | Sensor / Source | Signals |
|---|---|---|
| EEG / PPG | Muse S (Athena) | TP9, AF7, AF8, TP10 at 256 Hz EEG; optical PPG at 64 Hz |
| Eye-tracking | Varjo headset | Gaze x/y, pupil size, blink, approximately 200 Hz |
| VR logs | Interaction telemetry | UI events, kiosk picks, charge amount, points, AI usage |
| Driving controls | Steering wheel and pedal rig | Physical driving behaviour in BeamNG VR environment |

- VR environment: BeamNG + Varjo
- Route: 15 EV charging stations
- Choice: 3 kiosks per station
- Coupons: real / deep-deceptive conditions
- Participants: 40
- Station-level master table: 405 rows
- Session-level master table: 40 participants

Raw participant data are not included in this repository.

## Preprocessing

### EEG pipeline
1. Artifact detection using robust z-score
2. 1-40 Hz band-pass filter
3. 50 Hz notch filter
4. Station-window alignment
5. Welch power spectral density bands
6. Cognitive state scores: stress, load, attention
7. 128-dimensional EEG embeddings

### Eye-tracking pipeline
1. Gaze to area-of-interest mapping
2. Fixation detection
3. 12 dependent variables
4. AOI dwell shares
5. 128-dimensional gaze embeddings

### HRV pipeline, session-level only
1. PPG peak detection
2. RR interval extraction
3. RR validity check
4. Time-domain HRV metrics
5. Frequency-domain HRV metrics
6. Non-linear HRV metrics
7. LF/HF audit, de-prioritized after validity check

HRV was attached as a session-level covariate, not treated as station-level signal.

## Synchronization and Integration

EEG and eye-tracking were joined at station level using:

```text
participant_id + station_id
```

HRV was attached at session level. This produced:

- Station-level master table: 405 rows
- Session-level master table: 40 participants

## Modelling

Validation used participant-level splits, leave-subjects-out only. Leakage fields were removed before modelling. F1 was the headline metric because targets were class-imbalanced.

| Model family | Input | Model |
|---|---|---|
| EEG model | 128-D EEG embeddings | Logistic Regression per target |
| Gaze + interaction model | 128-D gaze embeddings | ExtraTrees |
| Fusion model | 256-D concatenation, 128 EEG + 128 gaze | ExtraTrees, multi-task model, LSTM, attention-LSTM, Transformer |

Sequence models were implemented in Python with Keras / TensorFlow.

## Key Findings

| Target | F1 score | Interpretation |
|---|---:|---|
| `unsafe_choice` | 0.69-0.78 | Most learnable target |
| `ai_used` | 0.57 | Moderate learnability |
| `ai_followed` | 0.50 | Moderate learnability |
| `ai_usage_increased` | 0.36, unstable | Severe class imbalance |
| `ai_usage_decreased` | 0.35, unstable | Severe class imbalance |

- Unsafe choice was the most learnable behavioural target.
- AI-usage-change targets were unstable, F1 approximately 0.35-0.36, due to severe class imbalance. This was reported, not hidden.
- Best balanced model across targets: **ExtraTrees**.
- Participant-level validation was used to estimate performance on unseen people, not unseen stations from the same person.

## Downstream Applications

- Real-time risk flagging from gaze and EEG
- Adaptive VR interfaces that surface AI support when cognitive load is high
- Safer EV-kiosk UI design with clearer coupon-authenticity cues
- Explainable AI recommendations
- Human-in-the-loop security settings

## Limitations

- Small participant sample, 40 participants.
- Consumer-grade EEG with 4 channels, limited spatial resolution.
- HRV was session-level only and could not support station-level causal claims.
- AI-usage-change targets had severe imbalance and unstable F1.
- VR behaviour may not fully transfer to real-world EV charging decisions.
- Prediction does not prove that EEG or gaze caused the choice.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── notebooks/
├── results/
└── figures/
```

Do not upload raw EEG, PPG, eye-tracking, or identifiable participant data.

## Installation

```bash
pip install -r requirements.txt
```

## Contact / Citation

**Saumya**  
Email: saumya23.official@gmail.com  
GitHub: https://github.com/saumyalabs  
LinkedIn: https://www.linkedin.com/in/saumya-32baba203/

If you use this work, please cite:

```bibtex
@misc{saumya2026_ev_vr,
  author = {Saumya},
  title = {EV Charging VR Simulation: EEG, Eye-Tracking and AI Assistant Behaviour},
  year = {2026},
  howpublished = {GitHub repository},
  url = {https://github.com/saumyalabs}
}
```
