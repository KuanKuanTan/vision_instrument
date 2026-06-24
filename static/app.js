const KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const INSTRUMENTS = ["Piano", "Organ", "Guitar", "EPiano", "Pad"];
const OVERRIDES = ["Auto", "1", "2", "3", "4", "5", "6", "7"];

const video = document.getElementById("video");
const startCameraButton = document.getElementById("startCamera");
const startLiveButton = document.getElementById("startLive");
const stopLiveButton = document.getElementById("stopLive");
const summary = document.getElementById("summary");
const chordName = document.getElementById("chordName");
const liveState = document.getElementById("liveState");

const leftCanvas = document.getElementById("leftCanvas");
const rightCanvas = document.getElementById("rightCanvas");
const leftStatus = document.getElementById("leftStatus");
const rightStatus = document.getElementById("rightStatus");

const keySelect = document.getElementById("key");
const instrumentSelect = document.getElementById("instrument");
const leftOverrideSelect = document.getElementById("leftOverride");
const rightOverrideSelect = document.getElementById("rightOverride");
const mirrorCanvas = document.createElement("canvas");
const appMode = document.body.dataset.appMode || "cnn";

let stream = null;
let pollTimer = null;
let inFlight = false;
let audioContext = null;
let masterGain = null;
let voices = [];
let lastChordKey = "";
let noiseBuffer = null;

const INSTRUMENT_PATCHES = {
  Piano: {
    masterGain: 0.34,
    attack: 0.01,
    release: 1.2,
    oscillators: [
      { type: "triangle", gain: 1.0, detune: 0 },
      { type: "sine", gain: 0.45, detune: 7 },
      { type: "triangle", gain: 0.2, detune: -5 },
    ],
    filter: { type: "lowpass", frequency: 2200, q: 0.7 },
    transient: { type: "lowpass", frequency: 2400, gain: 0.03, duration: 0.05 },
  },
  Organ: {
    masterGain: 0.24,
    attack: 0.04,
    release: 0.55,
    oscillators: [
      { type: "sine", gain: 0.85, detune: 0 },
      { type: "sine", gain: 0.4, detune: 1200 },
      { type: "sine", gain: 0.22, detune: 1902 },
    ],
    filter: { type: "lowpass", frequency: 3200, q: 0.3 },
  },
  Guitar: {
    masterGain: 0.3,
    attack: 0.006,
    release: 0.75,
    oscillators: [
      { type: "triangle", gain: 0.8, detune: 0 },
      { type: "sawtooth", gain: 0.16, detune: 3 },
      { type: "triangle", gain: 0.12, detune: -12 },
    ],
    filter: { type: "bandpass", frequency: 1700, q: 0.9 },
    transient: { type: "highpass", frequency: 1800, gain: 0.05, duration: 0.035 },
  },
  EPiano: {
    masterGain: 0.28,
    attack: 0.012,
    release: 0.9,
    oscillators: [
      { type: "triangle", gain: 0.75, detune: 0 },
      { type: "square", gain: 0.18, detune: 1200 },
      { type: "sine", gain: 0.22, detune: 2400 },
    ],
    filter: { type: "lowpass", frequency: 2600, q: 0.6 },
    transient: { type: "bandpass", frequency: 1500, gain: 0.018, duration: 0.045 },
  },
  Pad: {
    masterGain: 0.22,
    attack: 0.18,
    release: 1.6,
    oscillators: [
      { type: "sawtooth", gain: 0.35, detune: -7 },
      { type: "sawtooth", gain: 0.35, detune: 7 },
      { type: "sine", gain: 0.22, detune: 1200 },
    ],
    filter: { type: "lowpass", frequency: 1800, q: 1.1 },
  },
};

function fillSelect(select, options, defaultValue) {
  for (const value of options) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    if (value === defaultValue) option.selected = true;
    select.appendChild(option);
  }
}

fillSelect(keySelect, KEYS, "C");
fillSelect(instrumentSelect, INSTRUMENTS, "Piano");
fillSelect(leftOverrideSelect, OVERRIDES, "Auto");
fillSelect(rightOverrideSelect, OVERRIDES, "Auto");

async function startCamera() {
  if (stream) return;
  stream = await navigator.mediaDevices.getUserMedia({
    video: { width: 960, height: 720, facingMode: "user" },
    audio: false,
  });
  video.srcObject = stream;
  await video.play();
}

function ensureAudio() {
  if (audioContext) return;
  audioContext = new AudioContext();
  masterGain = audioContext.createGain();
  masterGain.gain.value = 0.32;
  masterGain.connect(audioContext.destination);
  noiseBuffer = createNoiseBuffer(audioContext);
}

function midiToFreq(midiNote) {
  return 440 * Math.pow(2, (midiNote - 69) / 12);
}

function createNoiseBuffer(context) {
  const length = Math.max(1, Math.floor(context.sampleRate * 0.15));
  const buffer = context.createBuffer(1, length, context.sampleRate);
  const data = buffer.getChannelData(0);
  for (let index = 0; index < length; index += 1) {
    data[index] = (Math.random() * 2 - 1) * (1 - index / length);
  }
  return buffer;
}

function clearVoices() {
  if (!audioContext) return;
  const now = audioContext.currentTime;
  for (const voice of voices) {
    voice.gain.gain.cancelScheduledValues(now);
    voice.gain.gain.setTargetAtTime(0.0001, now, voice.releaseTime ?? 0.12);
    for (const source of voice.sources) {
      source.stop(now + Math.max(0.22, (voice.releaseTime ?? 0.12) * 4));
    }
  }
  voices = [];
}

function scheduleTransient(voiceInput, patch, freq, now) {
  if (!patch.transient || !noiseBuffer) return [];

  const noise = audioContext.createBufferSource();
  const gain = audioContext.createGain();
  const filter = audioContext.createBiquadFilter();
  const transientGain = patch.transient.gain * (1 + Math.min(freq, 880) / 3000);

  noise.buffer = noiseBuffer;
  filter.type = patch.transient.type;
  filter.frequency.value = patch.transient.frequency;
  gain.gain.value = 0.0001;

  noise.connect(filter);
  filter.connect(gain);
  gain.connect(voiceInput);

  gain.gain.cancelScheduledValues(now);
  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.linearRampToValueAtTime(transientGain, now + 0.003);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + patch.transient.duration);

  noise.start(now);
  noise.stop(now + patch.transient.duration + 0.02);
  return [noise];
}

function buildVoice(freq, instrument, index) {
  const patch = INSTRUMENT_PATCHES[instrument] || INSTRUMENT_PATCHES.Piano;
  const voiceGain = audioContext.createGain();
  const filter = audioContext.createBiquadFilter();
  const stereoPanner = audioContext.createStereoPanner();
  const oscillators = [];

  filter.type = patch.filter.type;
  filter.frequency.value = patch.filter.frequency;
  filter.Q.value = patch.filter.q;
  voiceGain.gain.value = 0.0001;
  stereoPanner.pan.value = index === 0 ? -0.12 : index === 1 ? 0 : 0.12;

  filter.connect(voiceGain);
  voiceGain.connect(stereoPanner);
  stereoPanner.connect(masterGain);

  for (const partial of patch.oscillators) {
    const oscillator = audioContext.createOscillator();
    const partialGain = audioContext.createGain();

    oscillator.type = partial.type;
    oscillator.frequency.value = freq;
    oscillator.detune.value = partial.detune;
    partialGain.gain.value = partial.gain;

    oscillator.connect(partialGain);
    partialGain.connect(filter);
    oscillator.start();
    oscillators.push(oscillator);
  }

  const transientSources = scheduleTransient(filter, patch, freq, audioContext.currentTime);

  return {
    gain: voiceGain,
    patch,
    sources: [...oscillators, ...transientSources],
  };
}

function playChord(midiNotes, instrument) {
  ensureAudio();
  if (!midiNotes.length) {
    stopLiveAudio();
    return;
  }
  const chordKey = `${instrument}:${midiNotes.join("-")}`;
  if (chordKey === lastChordKey) return;
  lastChordKey = chordKey;

  clearVoices();
  const now = audioContext.currentTime;
  const patch = INSTRUMENT_PATCHES[instrument] || INSTRUMENT_PATCHES.Piano;
  masterGain.gain.cancelScheduledValues(now);
  masterGain.gain.setTargetAtTime(patch.masterGain, now, 0.03);
  voices = midiNotes.map((note, index) => {
    const freq = midiToFreq(note);
    const voice = buildVoice(freq, instrument, index);
    const targetGain = (0.24 / midiNotes.length) * (patch.masterGain / 0.24);
    voice.gain.gain.cancelScheduledValues(now);
    voice.gain.gain.setValueAtTime(0.0001, now);
    voice.gain.gain.linearRampToValueAtTime(targetGain, now + patch.attack + index * 0.01);
    voice.releaseTime = patch.release;
    return voice;
  });
}

function stopLiveAudio() {
  lastChordKey = "";
  clearVoices();
}

function drawMirroredFrame() {
  const width = video.videoWidth || 960;
  const height = video.videoHeight || 720;
  const context = mirrorCanvas.getContext("2d");

  mirrorCanvas.width = width;
  mirrorCanvas.height = height;
  context.save();
  context.clearRect(0, 0, width, height);
  context.translate(width, 0);
  context.scale(-1, 1);
  context.filter = appMode === "cnn" ? "grayscale(100%) contrast(115%)" : "none";
  context.drawImage(video, 0, 0, width, height);
  context.restore();

  return mirrorCanvas;
}

function drawSide(canvas, sourceX, sourceWidth, statusNode, label, sourceCanvas) {
  const context = canvas.getContext("2d");
  const height = sourceCanvas.height;

  canvas.width = sourceWidth;
  canvas.height = height;
  context.clearRect(0, 0, sourceWidth, height);
  context.drawImage(sourceCanvas, sourceX, 0, sourceWidth, height, 0, 0, sourceWidth, height);
  statusNode.textContent = label;
  return canvas.toDataURL("image/jpeg", 0.92);
}

function captureSides() {
  if (!stream || !video.videoWidth || !video.videoHeight) {
    throw new Error("Camera is not ready yet.");
  }

  const mirroredFrame = drawMirroredFrame();
  const half = Math.floor(mirroredFrame.width / 2);
  const leftImage = drawSide(leftCanvas, 0, half, leftStatus, "Left hand", mirroredFrame);
  const rightImage = drawSide(
    rightCanvas,
    half,
    mirroredFrame.width - half,
    rightStatus,
    "Right hand",
    mirroredFrame
  );
  return { leftImage, rightImage };
}

async function pollPrediction() {
  if (inFlight) return;
  inFlight = true;
  try {
    const { leftImage, rightImage } = captureSides();
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        left_image: leftImage,
        right_image: rightImage,
        key: keySelect.value,
        instrument: instrumentSelect.value,
        left_override: leftOverrideSelect.value,
        right_override: rightOverrideSelect.value,
      }),
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Prediction failed.");
    }

    summary.textContent = payload.summary;
    chordName.textContent = payload.chord_name;
    liveState.textContent = payload.ready ? "Running" : "Waiting";
    playChord(payload.midi_notes, payload.instrument);
  } catch (error) {
    summary.textContent = error.message;
    liveState.textContent = "Error";
  } finally {
    inFlight = false;
  }
}

async function startLive() {
  await startCamera();
  ensureAudio();
  if (audioContext.state === "suspended") {
    await audioContext.resume();
  }
  if (pollTimer) return;
  liveState.textContent = "Starting";
  await pollPrediction();
  pollTimer = window.setInterval(pollPrediction, 250);
}

function stopLive() {
  if (pollTimer) {
    window.clearInterval(pollTimer);
    pollTimer = null;
  }
  stopLiveAudio();
  leftStatus.textContent = "Idle";
  rightStatus.textContent = "Idle";
  liveState.textContent = "Stopped";
}

startCameraButton.addEventListener("click", async () => {
  try {
    await startCamera();
    summary.textContent = "Camera is ready. Place your left and right hands in the marked areas.";
    liveState.textContent = "Camera ready";
  } catch (error) {
    summary.textContent = `Camera start failed: ${error.message}`;
    liveState.textContent = "Error";
  }
});

startLiveButton.addEventListener("click", async () => {
  try {
    await startLive();
  } catch (error) {
    summary.textContent = error.message;
    liveState.textContent = "Error";
  }
});

stopLiveButton.addEventListener("click", () => {
  stopLive();
});

window.addEventListener("beforeunload", () => {
  stopLive();
  if (stream) {
    for (const track of stream.getTracks()) {
      track.stop();
    }
  }
});
