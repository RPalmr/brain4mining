# Minecraft Java demo with BRAND

This demo connects neural activation features to Minecraft Java Edition on macOS. It supports a synthetic signal generator and a replay of **real recorded EEG** from the [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/). `minecraft_decoder` reads `minecraft_features` and publishes `minecraft_actions`. The focus-independent smooth adapter controls a separate [Craftless](https://github.com/minekube/craftless) Minecraft client.

No neural device is connected in this demo. The seven channels in each `features` JSON array correspond, in order, to `forward`, `back`, `left`, `right`, `jump`, `attack`, and `use`. Values near 1 mean active; values near 0 mean inactive. The BRAND decoder uses 0.7 to turn an action on and 0.45 to turn it off. The smooth adapter releases all controls if updates stop for 350 ms, and always releases them when the graph stops.

## Real recorded EEG path

Install the EEG dependencies, download the public subject 1 runs, train a decoder, and inspect the held-out report:

```bash
uv pip install --python .venv/bin/python -r brand-modules/minecraft/requirements-eeg.txt
.venv/bin/python brand-modules/minecraft/eeg/train_physionet.py
cat Data/eeg/models/physionet_s001_report.json
```

The trainer uses [MNE's EEGBCI loader](https://mne.tools/stable/generated/mne.datasets.eegbci.load_data.html) to acquire EDF recordings and their task annotations. It extracts one labeled two-second window from each cue/rest segment using seven sensorimotor electrodes. Mu (8–12 Hz) and beta (13–30 Hz) band powers feed a classifier selected by cross-validation on runs 4, 6, 8, and 10. Runs 12 and 14 are held out until final evaluation. The model and report are saved under ignored `Data/eeg/models/`.

The four imagery tasks are mapped to left, right, forward, and back; rest maps to idle. This mapping is a game-control convention, not an interpretation that the recording participant intended those Minecraft actions. `jump`, `attack`, and `use` have **no EEG training examples** and remain at zero. The recorded participant is not the local user.

The initial subject 1 model is an **integration prototype**. Its held-out macro F1 is 0.166 and balanced accuracy is 0.185; overall accuracy is 0.217 versus 0.500 for always predicting idle. With the seven-score gate, some idle windows still produce actions. Read the report before enabling game control. This model is not reliable enough for intended movement.

Replay the held-out EEG without publishing commands first:

```bash
.venv/bin/python brand-modules/minecraft/eeg/replay_physionet.py --limit-seconds-per-run 30 --speed 1
```

For the local BRAND graph and connected Craftless client described below, publish the recorded EEG at its original pace and show the visual strip:

```bash
.venv/bin/python brand-modules/minecraft/eeg/replay_physionet.py --publish --redis-port 16379 --speed 1
.venv/bin/python brand-modules/minecraft/neural_overlay.py --redis-port 16379
```

The replay publishes 160 Hz recorded samples in 0.25-second chunks to `eeg_samples`, classifier probabilities and original task labels to `eeg_predictions`, and seven action scores to `minecraft_features`. `minecraft_decoder` and `minecraft_smooth_adapter` consume the scores just as they do for the synthetic demo. The overlay identifies the source as **RECORDED EEG • PUBLIC DATA**. Replay is read-only to the EEG files; stop it with Ctrl-C to publish an idle feature vector. An EEG headset and a device-specific acquisition bridge are still required for live personal control.

## Focus-independent live demo

The live demo uses a separate **Minecraft 1.21.6 Fabric client**, controlled by Craftless, and a local 1.21.6 server on `127.0.0.1:25586`. It does not use or change the signed-in 26.3 world. The Craftless client is named `bci-move`, and its local API listens on `127.0.0.1:18080`. The recommended graph is [`graphs/minecraft_smooth.yaml`](graphs/minecraft_smooth.yaml). Its adapter finds the exact Craftless client process, sends held controls to that process, and releases them when the signal stops. Set `pauseOnLostFocus:false` in the Craftless instance's `options.txt` before launch so movement continues while another window has focus.

Build the decoder and Craftless adapter, then start BRAND and the graph:

```bash
make -C brand-modules/minecraft/nodes/minecraft_decoder
make -C brand-modules/minecraft/nodes/minecraft_smooth_adapter
cd brand
source setup_mac.sh
supervisor
# In a second terminal from brand/:
redis-cli XADD supervisor_ipstream '*' commands startGraph file ../brand-modules/minecraft/graphs/minecraft_smooth.yaml
```

With a connected Craftless client, publish simulated activations from the repository root:

```bash
python brand-modules/minecraft/demo_signal.py --sequence 'forward:3,forward+left:1,forward:3,forward+right:1' --countdown 0
```

The smooth adapter holds forward/back, Space, and mouse buttons while their decoded signals remain active. Left/right turn the view at 45 degrees per second through small Craftless camera updates. The decoder applies a 0.4 exponential moving average to each feature channel before its hysteresis thresholds, which rejects a single noisy spike at the 10 Hz demo rate. The adapter releases all controls if updates stop for 350 ms. It writes position, rotation, and active-control telemetry to `minecraft_telemetry` about once per second. Its target process is found from Craftless's `client.log`; if the client restarts, restart the graph so it discovers the new process ID.

Open the live decoding strip while the graph and signal generator are running:

```bash
python brand-modules/minecraft/neural_overlay.py
```

If BRAND is on another port, pass `--redis-port PORT` (the current demo uses 16379). The strip follows macOS Spaces and sits above Minecraft. It shows either seven synthetic feature traces or seven recorded EEG electrode traces, the actual smoothed values published by the decoder in `minecraft_decode_debug`, threshold evidence, lit control outputs, and game position. Its title identifies the active signal source. Drag the top edge to move it, or click × to close it.

[`graphs/minecraft_craftless.yaml`](graphs/minecraft_craftless.yaml) remains available as a pathfinding fallback. Its adapter maps `forward` and `back` to short navigation plans and `left` and `right` to 30-degree camera turns. It ignores `jump`, `attack`, and `use`. Those discrete moves can appear jumpy. Navigation can be blocked by terrain; inspect the adapter's state stream for errors.

For a continuous autonomous demonstration, add `--repeat` and use a longer cycle such as `--sequence 'forward:3,forward+left:1,forward:3,forward+right:1,back:3'`. Stop it with Ctrl-C. Both Craftless adapters close Minecraft's Game Menu automatically, so a paused menu does not silently block the demonstration.

## Setup

1. Set up BRAND on this Mac using [`brand/README.md`](../../brand/README.md). Its macOS path uses `bootstrap_mac.sh`, `conda activate rt`, and `make`. This module lives in `brand-modules/minecraft`, where BRAND's Makefile discovers it.
2. From the repository root, build only the two Python nodes if you already have BRAND installed:

   ```bash
   make -C brand-modules/minecraft/nodes/minecraft_decoder
   make -C brand-modules/minecraft/nodes/minecraft_adapter
   ```

3. In a terminal, start BRAND from its directory:

   ```bash
   cd brand
   source setup_mac.sh
   supervisor
   ```

4. In another terminal, start the graph:

   ```bash
   redis-cli XADD supervisor_ipstream '*' commands startGraph file ../brand-modules/minecraft/graphs/minecraft_demo.yaml
   ```

5. In another terminal, publish a short synthetic sequence:

   ```bash
   python brand-modules/minecraft/demo_signal.py --countdown 5
   ```

The graph defaults to `dry_run: true`, so the adapter prints `PRESS` and `RELEASE` lines. Once those look right, change `dry_run` to `false` in the graph YAML, stop and restart the graph, and rerun the signal script. Keep Minecraft in the foreground before the countdown ends. For live input, macOS must grant Accessibility access to the terminal app running BRAND in **System Settings → Privacy & Security → Accessibility**. Minecraft's controls should use their default keys and mouse buttons.

To stop the graph:

```bash
redis-cli XADD supervisor_ipstream '*' commands stopGraph
```

Try another sequence with `--sequence 'forward:2,left:1,jump:0.5,idle:1'`. Each segment is a `+`-joined set of actions followed by seconds. The simulator sends features at 10 Hz with small random noise. A future device-specific decoder can publish the same seven-element feature array to `minecraft_features`, or publish `{"actions": ["forward", ...]}` to `minecraft_actions` and omit the demo decoder node.
