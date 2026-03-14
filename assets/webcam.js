const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const ws = new WebSocket(`ws://${location.host}/ws`);

navigator.mediaDevices.getUserMedia({video: true})
    .then(stream => { video.srcObject = stream; })
    .catch(err => console.error("Erro ao acessar webcam:", err));

function sendFrame() {
    if (ws.readyState === WebSocket.OPEN) {
        const qualityValue = document.getElementById('quality').value;
        const showLandmarks = document.getElementById('landmarks').checked;

        // Espelhar a imagem (modo selfie)
        ctx.save();
        ctx.scale(-1, 1);
        ctx.translate(-640, 0);
        ctx.drawImage(video, 0, 0, 640, 480);
        ctx.restore();
        
        const data = canvas.toDataURL('image/jpeg', qualityValue / 100);
        ws.send(JSON.stringify({
            image: data,
            quality: qualityValue,
            draw_landmarks: showLandmarks
        }));
    }
}

let lastTime = performance.now();
let frameCount = 0;
const fpsLabel = document.getElementById('fps');

ws.onmessage = (e) => {
    // Cálculo de FPS
    frameCount++;
    const now = performance.now();
    if (now - lastTime >= 1000) {
        fpsLabel.innerText = `FPS: ${frameCount}`;
        frameCount = 0;
        lastTime = now;
    }

    const data = JSON.parse(e.data);
    
    // Atualizar labels no frontend
    const labelDiv = document.getElementById('labels');
    if (data.results && data.results.length > 0) {
        labelDiv.innerHTML = data.results.map(res => 
            `<span style="color: ${res.hand === 'Esquerda' ? 'cyan' : 'yellow'}">
                ${res.hand}: ${res.gesture} (${res.confidence}%)
            </span>`
        ).join(' | ');
    } else {
        labelDiv.innerHTML = "<span style='color: red'>Nenhuma mão detectada</span>";
    }

    // Atualizar imagem de gesto se houver match em 2 mãos
    const gestureImg = document.getElementById('gesture-img');
    const gesturePlaceholder = document.getElementById('gesture-placeholder');
    
    if (data.match) {
        // Assume que o nome do gesto no modelo bate com o nome do arquivo .png
        gestureImg.src = `/images/gestures/${data.match}.png`;
        gestureImg.style.display = 'block';
        gesturePlaceholder.style.display = 'none';
    } else {
        gestureImg.style.display = 'none';
        gesturePlaceholder.style.display = 'flex'; // Mantém flex para centralizar texto
    }

    // Atualizar imagem no canvas
    const img = new Image();
    img.onload = () => ctx.drawImage(img, 0, 0);
    img.src = data.image;
    
    requestAnimationFrame(sendFrame);
};

ws.onopen = sendFrame;
ws.onerror = (err) => console.error("Erro no WebSocket:", err);
