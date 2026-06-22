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

function drawSide(canvas, sourceX, sourceWidth, statusNode, label) {
  const context = canvas.getContext("2d");
  const width = video.videoWidth || 960;
  const height = video.videoHeight || 720;
  canvas.width = sourceWidth;
  canvas.height = height;
  context.filter = "grayscale(100%) contrast(115%)";
  context.drawImage(video, sourceX, 0, sourceWidth, height, 0, 0, sourceWidth, height);
  statusNode.textContent = label;
  return canvas.toDataURL("image/jpeg", 0.92);
}

function captureSides() {
  if (!stream || !video.videoWidth || !video.videoHeight) {
    throw new Error("攝影機尚未準備完成。");
  }
  const width = video.videoWidth;
  const half = Math.floor(width / 2);
  const leftImage = drawSide(leftCanvas, 0, half, leftStatus, "辨識中");
  const rightImage = drawSide(rightCanvas, half, width - half, rightStatus, "辨識中");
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
      throw new Error(payload.detail || "辨識失敗。");
    }

    summary.textContent = payload.summary;
    chordName.textContent = payload.chord_name;
    liveState.textContent = "即時演奏中";
    playChord(payload.midi_notes, payload.instrument);
  } catch (error) {
    summary.textContent = error.message;
    liveState.textContent = "錯誤";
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
  liveState.textContent = "啟動中";
  await pollPrediction();
  pollTimer = window.setInterval(pollPrediction, 250);
}

function stopLive() {
  if (pollTimer) {
    window.clearInterval(pollTimer);
    pollTimer = null;
  }
  stopLiveAudio();
  leftStatus.textContent = "待機";
  rightStatus.textContent = "待機";
  liveState.textContent = "已停止";
}

startCameraButton.addEventListener("click", async () => {
  try {
    await startCamera();
    summary.textContent = "攝影機已準備完成。左手放左半邊，右手放右半邊。";
    liveState.textContent = "攝影機就緒";
  } catch (error) {
    summary.textContent = `攝影機錯誤：${error.message}`;
    liveState.textContent = "錯誤";
  }
});

startLiveButton.addEventListener("click", async () => {
  try {
    await startLive();
  } catch (error) {
    summary.textContent = error.message;
    liveState.textContent = "錯誤";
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
