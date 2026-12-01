const $ = (id) => document.getElementById(id);
const icons = {palm:'✋',fist:'✊',peace:'✌️',like:'👍',dislike:'👎',call:'🤙',ok:'👌',rock:'🤘',one:'☝️',stop:'🖐️'};
let stream = null, generation = 0, ready = false, processed = 0, events = [], lastGesture = null;
let uploadedFile = null, imageUrl = null, latest = null;
const canvas = document.createElement('canvas');
const context = canvas.getContext('2d');
const pretty = (label) => label.replaceAll('_', ' ').replace(/^./, c => c.toUpperCase());
function notice(message, error = false) { $('notice').textContent = message; $('notice').classList.toggle('error', error); }
async function api(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || 'Request failed. Please retry.');
  return data;
}
async function loadModel() {
  $('load-model').disabled = true;
  try {
    await api('/api/load', {method:'POST'});
    notice('Loading model weights. The first download may take several minutes.');
    pollModel();
  } catch (error) { notice(error.message, true); $('load-model').disabled = false; }
}
async function pollModel() {
  try {
    const state = await api('/api/status');
    $('model-status').textContent = `Model ${state.status}`;
    $('device').textContent = state.device?.toUpperCase() || '—';
    $('model-link').href = `https://huggingface.co/${state.model_id}`;
    ready = state.status === 'ready';
    if (ready) {
      $('load-model').textContent = 'Model ready ✓';
      $('load-model').disabled = true;
      notice(`Ready · ${state.labels.length} gesture classes. Enable your camera or upload an image.`);
      if (uploadedFile) recognizeImage();
    } else if (state.status === 'error') {
      notice(state.error, true); $('load-model').disabled = false; $('load-model').textContent = 'Retry model';
    } else if (state.status === 'loading') { setTimeout(pollModel, 1500); }
  } catch (error) { notice('Cannot reach the Python server. Check that it is running.', true); $('load-model').disabled = false; }
}
function stopCamera() {
  generation++;
  stream?.getTracks().forEach(track => track.stop());
  stream = null; $('video').srcObject = null; $('video').hidden = true;
  $('start-camera').disabled = false; $('camera-select').disabled = false;
  $('toggle-camera').disabled = true; $('empty').hidden = false;
  $('stream-status').textContent = 'Standby';
  latest = null; renderPrediction();
}
async function refreshCameras() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cameras = devices.filter(device => device.kind === 'videoinput' && device.deviceId);
    const selected = $('camera-select').value;
    const activeId = stream?.getVideoTracks()[0]?.getSettings().deviceId;
    const select = $('camera-select');
    select.replaceChildren(new Option('Default camera', ''));
    cameras.forEach((camera, index) => select.add(new Option(camera.label || `Camera ${index + 1}`, camera.deviceId)));
    const preferred = activeId || selected;
    select.value = cameras.some(camera => camera.deviceId === preferred) ? preferred : '';
  } catch (error) {
    notice(`Camera list unavailable. ${error.message}`, true);
  }
}
async function startCamera() {
  const deviceId = $('camera-select').value;
  stopCamera();
  uploadedFile = null; $('uploaded').hidden = true;
  const token = generation;
  $('start-camera').disabled = true;
  $('camera-select').disabled = true;
  try {
    const videoConstraints = {width:{ideal:960},height:{ideal:720}};
    if (deviceId) videoConstraints.deviceId = {exact:deviceId};
    const camera = await navigator.mediaDevices.getUserMedia({video:videoConstraints,audio:false});
    if (token !== generation) { camera.getTracks().forEach(track => track.stop()); return; }
    stream = camera; $('video').srcObject = stream;
    await $('video').play();
    if (token !== generation) { camera.getTracks().forEach(track => track.stop()); return; }
    $('video').hidden = false; $('empty').hidden = true; $('toggle-camera').disabled = false;
    $('stream-status').textContent = 'Camera live';
    notice(ready ? 'Camera live. Hold a gesture clearly in view.' : 'Camera live. Load the model to enable recognition.');
    stream.getVideoTracks()[0].addEventListener('ended', () => { if (token === generation) stopCamera(); });
    cameraLoop(token);
    await refreshCameras();
  } catch (error) {
    if (token === generation) {
      stopCamera();
      notice(`Camera unavailable. ${error.message} Choose another camera or upload an image.`, true);
      await refreshCameras();
    }
  }
  finally {
    if (token === generation) {
      $('start-camera').disabled = false;
      $('camera-select').disabled = false;
    }
  }
}
async function cameraLoop(token) {
  if (!stream || token !== generation) return;
  if (ready && $('video').videoWidth) {
    const video = $('video');
    canvas.width = 640; canvas.height = Math.round(video.videoHeight / video.videoWidth * 640);
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    $('input-size').textContent = `${video.videoWidth} × ${video.videoHeight}`;
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.85));
    if (blob && token === generation) await recognize(blob, token);
  }
  if (token === generation) setTimeout(() => cameraLoop(token), Number($('interval').value));
}
async function recognize(blob, token) {
  try {
    const result = await api('/api/predict', {method:'POST',body:blob,headers:{'Content-Type':blob.type}});
    if (token !== generation) return;
    latest = result; processed++; $('frames').textContent = processed;
    renderPrediction();
    const top = result.predictions[0];
    const accepted = top.score >= Number($('threshold').value) / 100;
    if (accepted && top.label !== lastGesture) {
      events.unshift({time:new Date().toISOString(),gesture:top.label,confidence:top.score,inference_ms:result.inference_ms});
      events = events.slice(0,100); renderHistory();
    }
    lastGesture = accepted ? top.label : null;
    return true;
  } catch (error) { if (token === generation) notice(error.message, true); return false; }
}
function renderPrediction() {
  const top = latest?.predictions[0];
  const accepted = top && top.score >= Number($('threshold').value)/100;
  $('gesture-name').textContent = top ? (accepted ? pretty(top.label) : 'Uncertain') : 'Waiting for input';
  $('gesture-icon').textContent = accepted ? (icons[top.label] || '✋') : '◎';
  $('gesture-detail').textContent = top ? (accepted ? 'Above your confidence threshold' : `Best match · ${pretty(top.label)}`) : 'Start your camera or upload an image';
  $('confidence').textContent = top ? `${(top.score*100).toFixed(1)}%` : '—';
  $('confidence-bar').style.width = top ? `${top.score*100}%` : '0';
  $('latency').textContent = latest ? `${Math.round(latest.inference_ms)} ms` : '—';
  $('predictions').replaceChildren();
  if (!latest) { const p = document.createElement('p'); p.className='muted'; p.textContent='Results will appear here.'; $('predictions').append(p); return; }
  for (const prediction of latest.predictions) {
    const row = document.createElement('div'); row.className='prediction';
    const label = document.createElement('span'); label.textContent=pretty(prediction.label);
    const bar = document.createElement('div'); bar.className='bar';
    const fill = document.createElement('div'); fill.style.width=`${prediction.score*100}%`; bar.append(fill);
    const score = document.createElement('span'); score.textContent=`${(prediction.score*100).toFixed(1)}%`;
    row.append(label,bar,score); $('predictions').append(row);
  }
}
function renderHistory() {
  $('history').replaceChildren();
  if (!events.length) { const row=$('history').insertRow(); const cell=row.insertCell(); cell.colSpan=4; cell.className='empty-history'; cell.textContent='Your first gesture starts the timeline.'; }
  for (const event of events) {
    const row=$('history').insertRow();
    for (const value of [new Date(event.time).toLocaleTimeString(),pretty(event.gesture),`${(event.confidence*100).toFixed(1)}%`,`${Math.round(event.inference_ms)} ms`]) row.insertCell().textContent=value;
  }
}
async function recognizeImage() { const token=++generation; return await recognize(uploadedFile,token); }
$('load-model').onclick=loadModel;
$('start-camera').onclick=startCamera;
$('toggle-camera').onclick=stopCamera;
$('camera-select').onchange=() => { if (stream) startCamera(); };
navigator.mediaDevices?.addEventListener('devicechange', refreshCameras);
$('mirror').onchange=() => $('video').classList.toggle('mirrored',$('mirror').checked);
$('video').classList.add('mirrored');
$('threshold').oninput=() => { $('threshold-value').textContent=`${$('threshold').value}%`; renderPrediction(); };
$('interval').oninput=() => $('interval-value').textContent=`${$('interval').value} ms`;
$('file').onchange=async () => {
  const file=$('file').files[0]; if (!file) return;
  if (file.size>5*1024*1024) { notice('Choose an image smaller than 5 MB.',true); return; }
  stopCamera(); uploadedFile=file;
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  imageUrl=URL.createObjectURL(file); $('uploaded').src=imageUrl; $('uploaded').hidden=false; $('empty').hidden=true;
  $('stream-status').textContent='Image input'; $('input-size').textContent='STILL';
  notice(ready ? 'Recognizing your image…' : 'Image selected. Load the model to recognize it.');
  if (ready && await recognizeImage()) notice('Image processed. Try another image or enable the camera.');
  $('file').value='';
};
$('clear').onclick=() => { events=[]; lastGesture=null; renderHistory(); };
$('export').onclick=() => {
  const quote=value => `"${String(value).replaceAll('"','""')}"`;
  const csv=['time,gesture,confidence,inference_ms',...events.map(event => [event.time,event.gesture,event.confidence,event.inference_ms].map(quote).join(','))].join('\r\n');
  const url=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
  const link=document.createElement('a'); link.href=url; link.download='gesture-session.csv'; link.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
};
window.addEventListener('pagehide',stopCamera);
pollModel();
refreshCameras();
