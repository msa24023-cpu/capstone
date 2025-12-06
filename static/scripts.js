// Holographic Vehicle Detection UI - Optimized Scripts
let inputImage, overlay, ctx;
let detectionData = [];
let vehicleCounts = { car: 0, truck: 0, bus: 0, motorcycle: 0 };
let beepSound, scanSound;

// Initialize on page load
async function initElements() {
  inputImage = document.getElementById('inputImage');
  overlay = document.getElementById('overlay');
  ctx = overlay.getContext('2d');
  beepSound = document.getElementById('beepSound');
  scanSound = document.getElementById('scanSound');

  // Event listeners
  document.getElementById('imageUploader').addEventListener('change', onFileSelected);
  document.getElementById('detectBtn').addEventListener('click', onDetectClicked);
  document.getElementById('clearBtn').addEventListener('click', onClearClicked);
  
  // Confidence slider
  const confSlider = document.getElementById('conf');
  confSlider.addEventListener('input', (e) => {
    document.getElementById('confValue').textContent = parseFloat(e.target.value).toFixed(2);
  });

  addLogEntry('System initialized', 'system');
}

// File selection handler
function onFileSelected(e) {
  const file = e.target.files[0];
  if (!file) return;
  
  const url = URL.createObjectURL(file);
  
  inputImage.onload = () => {
    URL.revokeObjectURL(url);
    
    // Wait for image to be fully rendered in DOM
    setTimeout(() => {
      resizeCanvasToImage();
      
      document.querySelector('.img-wrapper').classList.add('active');
      document.getElementById('uploadPlaceholder').classList.add('hidden');
      document.getElementById('detectBtn').disabled = false;
      document.getElementById('imageSize').textContent = `${(file.size / 1024).toFixed(1)} KB`;
      
      addLogEntry(`Image loaded: ${inputImage.naturalWidth}x${inputImage.naturalHeight}`, 'system');
      
      // Redraw any existing detections if present
      if (detectionData.length > 0) {
        drawDetections(detectionData);
      }
    }, 150);
  };
  
  inputImage.src = url;
}

// Resize canvas to match displayed image
function resizeCanvasToImage() {
  // Get the actual rendered size of the image
  const rect = inputImage.getBoundingClientRect();
  
  // Set canvas internal resolution
  overlay.width = inputImage.clientWidth;
  overlay.height = inputImage.clientHeight;
  
  // Set canvas display size
  overlay.style.width = inputImage.clientWidth + 'px';
  overlay.style.height = inputImage.clientHeight + 'px';
  overlay.style.position = 'absolute';
  overlay.style.top = '0';
  overlay.style.left = '0';
  
  console.log('Canvas resized:', overlay.width, 'x', overlay.height);
  console.log('Image size:', inputImage.naturalWidth, 'x', inputImage.naturalHeight);
}

// Main detection function
async function onDetectClicked() {
  if (!inputImage?.src) {
    addLogEntry('Error: No image loaded', 'system');
    return;
  }
  
  playSound(scanSound);
  addLogEntry('Initiating vehicle scan...', 'system');
  
  const detectBtn = document.getElementById('detectBtn');
  detectBtn.textContent = 'SCANNING...';
  detectBtn.disabled = true;
  
  const startTime = performance.now();
  
  // Create canvas from image
  const temp = document.createElement('canvas');
  temp.width = inputImage.naturalWidth;
  temp.height = inputImage.naturalHeight;
  const tctx = temp.getContext('2d');
  tctx.drawImage(inputImage, 0, 0);

  temp.toBlob(async (blob) => {
    if (!blob) {
      addLogEntry('Error: Failed to create image blob', 'system');
      detectBtn.textContent = 'INITIATE SCAN';
      detectBtn.disabled = false;
      return;
    }
    
    const form = new FormData();
    form.append('file', blob, 'upload.jpg');
    const conf = parseFloat(document.getElementById('conf').value || '0.25');
    
    try {
      // Point to FastAPI backend on port 8000
      const resp = await fetch(`http://localhost:8000/detect?conf_threshold=${conf}`, { 
        method: 'POST', 
        body: form 
      });
      
      if (!resp.ok) {
        addLogEntry(`Server error: ${resp.statusText}`, 'system');
        return;
      }
      
      const data = await resp.json();
      const scanTime = ((performance.now() - startTime) / 1000).toFixed(2);
      
      console.log('Detection response:', data);
      
      document.getElementById('scanTime').textContent = `${scanTime}s`;
      
      detectionData = data.detections || [];
      
      // Ensure canvas is properly sized before drawing
      resizeCanvasToImage();
      
      drawDetections(detectionData);
      updateVehicleStats(detectionData);
      
      addLogEntry(`Scan complete: ${detectionData.length} vehicles detected`, 'detection');
      
      // Play beep for each detection (max 5)
      const beepCount = Math.min(detectionData.length, 5);
      for (let i = 0; i < beepCount; i++) {
        setTimeout(() => playSound(beepSound), i * 150);
      }
      
    } catch (err) {
      addLogEntry(`Request failed: ${err.message}`, 'system');
    } finally {
      detectBtn.textContent = 'INITIATE SCAN';
      detectBtn.disabled = false;
    }
  }, 'image/jpeg', 0.9);
}

// Draw detections with holographic effect
function drawDetections(dets) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  document.getElementById('connections').innerHTML = '';
  
  if (!dets?.length) return;

  // Calculate scale factors
  const scaleX = overlay.width / inputImage.naturalWidth;
  const scaleY = overlay.height / inputImage.naturalHeight;

  console.log('Drawing', dets.length, 'detections');
  console.log('Scale factors:', scaleX, scaleY);

  ctx.lineWidth = 3;
  ctx.font = 'bold 14px Courier New';

  dets.forEach((d, i) => {
    // Scale coordinates from original image to displayed size
    const x = d.xmin * scaleX;
    const y = d.ymin * scaleY;
    const w = (d.xmax - d.xmin) * scaleX;
    const h = (d.ymax - d.ymin) * scaleY;

    console.log(`Detection ${i}:`, {x, y, w, h, class: d.class_name, score: d.score});

    const color = `hsl(${(i * 40) % 360}, 100%, 50%)`;
    
    setTimeout(() => {
      ctx.strokeStyle = color;
      ctx.shadowColor = color;
      ctx.shadowBlur = 15;
      
      // Draw main bounding box
      ctx.strokeRect(x, y, w, h);
      
      // Corner accents
      const cornerSize = 15;
      ctx.lineWidth = 4;
      
      drawCorner(x, y, cornerSize, 'tl');
      drawCorner(x + w, y, cornerSize, 'tr');
      drawCorner(x, y + h, cornerSize, 'bl');
      drawCorner(x + w, y + h, cornerSize, 'br');
      
      ctx.lineWidth = 3;
      
      // Label
      const label = `${d.class_name.toUpperCase()} ${(d.score * 100).toFixed(0)}%`;
      const textWidth = ctx.measureText(label).width;
      const pad = 8;
      const textX = x;
      const textY = Math.max(20, y - 10);

      ctx.shadowBlur = 20;
      ctx.fillStyle = 'rgba(0, 0, 0, 0.8)';
      ctx.fillRect(textX, textY - 18, textWidth + pad * 2, 24);
      
      ctx.shadowBlur = 10;
      ctx.fillStyle = color;
      ctx.fillText(label, textX + pad, textY);
      
      createConnectionLine(x + w/2, y, color, i);
    }, i * 100);
  });
  
  ctx.shadowBlur = 0;
}

// Draw corner decoration
function drawCorner(x, y, size, type) {
  ctx.beginPath();
  if (type === 'tl') {
    ctx.moveTo(x, y + size);
    ctx.lineTo(x, y);
    ctx.lineTo(x + size, y);
  } else if (type === 'tr') {
    ctx.moveTo(x - size, y);
    ctx.lineTo(x, y);
    ctx.lineTo(x, y + size);
  } else if (type === 'bl') {
    ctx.moveTo(x, y - size);
    ctx.lineTo(x, y);
    ctx.lineTo(x + size, y);
  } else if (type === 'br') {
    ctx.moveTo(x - size, y);
    ctx.lineTo(x, y);
    ctx.lineTo(x, y - size);
  }
  ctx.stroke();
}

// Create animated connection line
function createConnectionLine(boxX, boxY, color, index) {
  const line = document.createElement('div');
  Object.assign(line.style, {
    position: 'absolute',
    left: boxX + 'px',
    top: (boxY - 30) + 'px',
    width: '2px',
    height: '30px',
    background: `linear-gradient(to bottom, transparent, ${color})`,
    boxShadow: `0 0 10px ${color}`,
    opacity: '0',
    animation: `fadeIn 0.5s ease forwards ${index * 0.1}s`
  });
  
  document.getElementById('connections').appendChild(line);
}

// Update vehicle statistics
function updateVehicleStats(dets) {
  vehicleCounts = { car: 0, truck: 0, bus: 0, motorcycle: 0 };
  
  dets.forEach(d => {
    if (vehicleCounts.hasOwnProperty(d.class_name)) {
      vehicleCounts[d.class_name]++;
    }
  });
  
  const countEl = document.getElementById('vehicleCount');
  countEl.classList.add('count-animate');
  setTimeout(() => countEl.classList.remove('count-animate'), 400);
  
  animateCounter(countEl, parseInt(countEl.textContent) || 0, dets.length, 500);
  
  const total = dets.length || 1;
  Object.keys(vehicleCounts).forEach(type => {
    const count = vehicleCounts[type];
    const percentage = (count / total) * 100;
    
    const countEl = document.querySelector(`.type-count[data-type="${type}"]`);
    const fillEl = document.querySelector(`.type-fill[data-type="${type}"]`);
    
    if (countEl && fillEl) {
      animateCounter(countEl, parseInt(countEl.textContent) || 0, count, 500);
      fillEl.style.width = percentage + '%';
    }
  });
}

// Animate counter
function animateCounter(element, start, end, duration) {
  const range = end - start;
  const increment = range / (duration / 16);
  let current = start;
  
  const timer = setInterval(() => {
    current += increment;
    if ((increment > 0 && current >= end) || (increment < 0 && current <= end)) {
      current = end;
      clearInterval(timer);
    }
    element.textContent = Math.round(current);
  }, 16);
}

// Add log entry
function addLogEntry(message, type = 'system') {
  const logEntries = document.getElementById('logEntries');
  const entry = document.createElement('div');
  entry.className = `log-entry ${type}`;
  entry.textContent = `[${new Date().toLocaleTimeString()}] ${message}`;
  
  logEntries.insertBefore(entry, logEntries.firstChild);
  
  while (logEntries.children.length > 20) {
    logEntries.removeChild(logEntries.lastChild);
  }
}

// Play sound
function playSound(audioElement) {
  if (audioElement) {
    audioElement.currentTime = 0;
    audioElement.play().catch(() => {});
  }
}

// Clear all data
function onClearClicked() {
  inputImage.src = '';
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  document.getElementById('connections').innerHTML = '';
  document.getElementById('imageUploader').value = '';
  document.getElementById('detectBtn').disabled = true;
  
  document.querySelector('.img-wrapper').classList.remove('active');
  document.getElementById('uploadPlaceholder').classList.remove('hidden');
  
  document.getElementById('scanTime').textContent = '--';
  document.getElementById('imageSize').textContent = '--';
  document.getElementById('vehicleCount').textContent = '0';
  
  vehicleCounts = { car: 0, truck: 0, bus: 0, motorcycle: 0 };
  Object.keys(vehicleCounts).forEach(type => {
    document.querySelector(`.type-count[data-type="${type}"]`).textContent = '0';
    document.querySelector(`.type-fill[data-type="${type}"]`).style.width = '0%';
  });
  
  detectionData = [];
  
  addLogEntry('System cleared and ready', 'system');
  playSound(scanSound);
}

// Handle window resize
window.addEventListener('resize', () => {
  if (inputImage?.src && inputImage.complete) {
    resizeCanvasToImage();
    if (detectionData.length > 0) {
      drawDetections(detectionData);
    }
  }
});

// Initialize when page loads
window.addEventListener('load', initElements);