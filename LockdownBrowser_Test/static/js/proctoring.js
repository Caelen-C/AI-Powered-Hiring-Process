// JavaScript for proctoring functionality

let webcamStream = null;
let webcamCanvas = null;
let webcamContext = null;
let screenCanvas = null;
let screenContext = null;
let faceDetectionInterval = null;
let snapshotInterval = null;

// Initialize proctoring system
function initProctoring(attemptId) {
    console.log('Initializing proctoring for attempt', attemptId);
    
    // Initialize webcam
    initWebcam();
    
    // Take periodic snapshots
    snapshotInterval = setInterval(() => {
        takeSnapshot(attemptId);
    }, 30000); // Every 30 seconds
}

// Initialize webcam access
async function initWebcam() {
    try {
        webcamStream = await navigator.mediaDevices.getUserMedia({ 
            video: { 
                width: 320, 
                height: 240,
                facingMode: 'user'
            } 
        });
        
        const videoElement = document.createElement('video');
        videoElement.srcObject = webcamStream;
        videoElement.autoplay = true;
        videoElement.style.display = 'none';
        document.body.appendChild(videoElement);
        
        // Create canvas for capturing still images
        webcamCanvas = document.createElement('canvas');
        webcamCanvas.width = 320;
        webcamCanvas.height = 240;
        webcamContext = webcamCanvas.getContext('2d');
        
        // Display webcam feed in the UI
        const webcamFeed = document.getElementById('webcam-feed');
        if (webcamFeed) {
            videoElement.style.display = 'block';
            videoElement.style.width = '100%';
            videoElement.style.height = '100%';
            videoElement.style.objectFit = 'cover';
            webcamFeed.innerHTML = '';
            webcamFeed.appendChild(videoElement);
        }
        
        // Simple face detection simulation
        // In a real implementation, you would use a library like face-api.js
        startFaceDetection(videoElement);
        
    } catch (error) {
        console.error('Error accessing webcam:', error);
        logProctoringEvent(attemptId, 'webcam_access_denied', 'User denied webcam access');
    }
}

// Initialize screen sharing
async function initScreenSharing() {
    try {
        const screenStream = await navigator.mediaDevices.getDisplayMedia({ 
            video: { cursor: 'always' } 
        });
        
        const videoElement = document.createElement('video');
        videoElement.srcObject = screenStream;
        videoElement.autoplay = true;
        videoElement.style.display = 'none';
        document.body.appendChild(videoElement);
        
        // Create canvas for capturing screenshots
        screenCanvas = document.createElement('canvas');
        screenCanvas.width = 1280;
        screenCanvas.height = 720;
        screenContext = screenCanvas.getContext('2d');
        
        // Listen for end of screen sharing
        screenStream.getVideoTracks()[0].addEventListener('ended', () => {
            logProctoringEvent(attemptId, 'screen_sharing_ended', 'User ended screen sharing');
            
            // Try to restart screen sharing
            setTimeout(() => {
                initScreenSharing();
            }, 2000);
        });
        
    } catch (error) {
        console.error('Error accessing screen sharing:', error);
        logProctoringEvent(attemptId, 'screen_sharing_denied', 'User denied screen sharing access');
    }
}

// Take webcam and screen snapshots
function takeSnapshot(attemptId) {
    // Capture webcam image
    let webcamImage = null;
    if (webcamCanvas && webcamContext && webcamStream && webcamStream.active) {
        const video = document.querySelector('video');
        webcamContext.drawImage(video, 0, 0, webcamCanvas.width, webcamCanvas.height);
        webcamImage = webcamCanvas.toDataURL('image/jpeg', 0.5);
    }
    
    // Capture screen image
    let screenImage = null;
    if (screenCanvas && screenContext) {
        try {
            const video = document.querySelectorAll('video')[1]; // Second video element for screen sharing
            if (video && video.srcObject && video.srcObject.active) {
                screenContext.drawImage(video, 0, 0, screenCanvas.width, screenCanvas.height);
                screenImage = screenCanvas.toDataURL('image/jpeg', 0.5);
            }
        } catch (error) {
            console.error('Error capturing screen:', error);
        }
    }
    
    // Send to server
    if (webcamImage || screenImage) {
        fetchAPI('/api/proctoring/snapshot', 'POST', {
            attempt_id: attemptId,
            webcam_image: webcamImage,
            screen_image: screenImage
        });
    }
}

// Simulate basic face detection
function startFaceDetection(videoElement) {
    // This is a very simplified simulation
    // In a real implementation, you would use a face detection library
    
    const attemptId = parseInt(document.querySelector('.test-container').dataset.attemptId);
    
    faceDetectionInterval = setInterval(() => {
        // Simulate occasional absence detection
        if (Math.random() < 0.05) { // 5% chance of triggering
            logProctoringEvent(attemptId, 'face_not_detected', 'Face not detected in webcam feed');
        }
    }, 10000); // Check every 10 seconds
}

// Log proctoring events
function logProctoringEvent(attemptId, eventType, details) {
    // Take a screenshot when an event occurs
    let screenshot = null;
    if (webcamCanvas && webcamContext) {
        const video = document.querySelector('video');
        if (video) {
            webcamContext.drawImage(video, 0, 0, webcamCanvas.width, webcamCanvas.height);
            screenshot = webcamCanvas.toDataURL('image/jpeg', 0.5);
        }
    }
    
    fetchAPI('/api/proctoring/event', 'POST', {
        attempt_id: attemptId,
        event_type: eventType,
        details: details,
        screenshot: screenshot
    });
    
    console.log(`Proctoring event: ${eventType} - ${details}`);
}

// Clean up proctoring resources
function cleanupProctoring() {
    if (webcamStream) {
        webcamStream.getTracks().forEach(track => track.stop());
    }
    
    if (faceDetectionInterval) {
        clearInterval(faceDetectionInterval);
    }
    
    if (snapshotInterval) {
        clearInterval(snapshotInterval);
    }
}

// If the window is closed or refreshed, clean up
window.addEventListener('beforeunload', cleanupProctoring);