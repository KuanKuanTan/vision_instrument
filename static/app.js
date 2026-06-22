const KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const INSTRUMENTS = ["Piano", "Guitar"];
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

let stream = null;
let pollTimer = null;
let inFlight = false;
let audioContext = null;
let masterGain = null;
let voices = [];
let lastChordKey = "";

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
  masterGain.gain.value = 0.14;
  masterGain.connect(audioContext.destination);
}

function midiToFreq(midiNote) {
  return 440 * Math.pow(2, (midiNote - 69) / 12);
}

function clearVoices() {
  if (!audioContext) return;
  const now = audioContext.currentTime;
  for (const voice of voices) {
    voice.gain.gain.cancelScheduledValues(now);
    voice.gain.gain.setTargetAtTime(0.0001, now, 0.08);
    voice.oscillator.stop(now + 0.2);
  }
  voices = [];
}

function buildVoice(freq, instrument, index) {
  const oscillator = audioContext.createOscillator();
  const gain = audioContext.createGain();
  const filter = audioContext.createBiquadFilter();

  if (instrument === "Piano") {
    oscillator.type = index % 2 === 0 ? "triangle" : "sine";
    filter.type = "lowpass";
    filter.frequency.value = 1600;
    gain.gain.value = 0.0001;
  } else {
    oscillator.type = "sawtooth";
    filter.type = "bandpass";
    filter.frequency.value = 1100;
    filter.Q.value = 1.2;
    gain.gain.value = 0.0001;
  }

  oscillator.frequency.value = freq;
  oscillator.connect(filter);
  filter.connect(gain);
  gain.connect(masterGain);
  oscillator.start();

  return { oscillator, gain };
}

function playChord(midiNotes, instrument) {
  ensureAudio();
  const chordKey = `${instrument}:${midiNotes.join("-")}`;
  if (chordKey === lastChordKey) return;
  lastChordKey = chordKey;

  clearVoices();
  const now = audioContext.currentTime;
  voices = midiNotes.map((note, index) => {
    const freq = midiToFreq(note);
    const voice = buildVoice(freq, instrument, index);
    voice.gain.gain.setTargetAtTime(0.11 / midiNotes.length, now, 0.06 + index * 0.015);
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
  context.filter = "grayscale(100%) contrast(115%)";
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
    liveState.textContent = "Running";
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
