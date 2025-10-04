document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const audioPreview = document.getElementById('audio-preview');
    const resultDiv = document.getElementById('result');
    const errorDiv = document.getElementById('error');
    const predictionSpan = document.getElementById('prediction');
    const confidenceBar = document.getElementById('confidence-bar');
    const confidenceText = document.getElementById('confidence');
    const riskLevel = document.getElementById('risk-level');
    const riskBar = document.getElementById('risk-bar');
    const resultContent = document.getElementById('result-content');
    const modelLeft = document.getElementById('model-left');
    const modelRight = document.getElementById('model-right');

    // Prevent default drag behaviors
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
        document.body.addEventListener(eventName, preventDefaults, false);
    });

    // Highlight drop zone when item is dragged over it
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, highlight, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, unhighlight, false);
    });

    // Handle dropped files
    dropZone.addEventListener('drop', handleDrop, false);
    dropZone.addEventListener('click', () => fileInput.click());
    
    // Handle file selection
    fileInput.addEventListener('change', handleFileSelect, false);

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    function highlight() {
        dropZone.classList.add('highlight');
    }

    function unhighlight() {
        dropZone.classList.remove('highlight');
    }

    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles(files);
    }

    function handleFileSelect(e) {
        const files = e.target.files;
        handleFiles(files);
    }

    function handleFiles(files) {
        if (files.length === 0) return;
        
        const file = files[0];
        const validTypes = ['audio/wav', 'audio/mp3', 'audio/ogg', 'audio/flac', 'audio/mpeg'];
        
        if (!validTypes.some(type => file.type.includes(type.split('/')[1]))) {
            showError('Please upload a valid audio file (WAV, MP3, OGG, or FLAC)');
            return;
        }
        
        if (file.size > 10 * 1024 * 1024) { // 10MB limit
            showError('File size should be less than 10MB');
            return;
        }
        
        // Reset UI
        hideError();
        resultDiv.classList.add('hidden');
        
        // Show loading state
        resultContent.innerHTML = `
            <div class="text-center py-8">
                <div class="spinner"></div>
                <p class="mt-4 text-gray-600">Analyzing audio file...</p>
            </div>
        `;
        resultDiv.classList.remove('hidden');
        
        // Preview audio
        const audioUrl = URL.createObjectURL(file);
        audioPreview.src = audioUrl;
        audioPreview.style.display = 'block';
        
        // Upload and analyze file with dual models
        uploadAndCompare(file);
    }

    async function uploadAndCompare(file) {
        const modelA = modelLeft ? modelLeft.value : 'wav2vec2';
        const modelB = modelRight ? modelRight.value : 'rf';

        const makeFormData = (model) => {
            const fd = new FormData();
            fd.append('file', file);
            fd.append('model', model);
            return fd;
        };

        try {
            const [resA, resB] = await Promise.all([
                fetch('/predict/', { method: 'POST', body: makeFormData(modelA) }),
                fetch('/predict/', { method: 'POST', body: makeFormData(modelB) })
            ]);

            if (!resA.ok) {
                const e = await safeJson(resA);
                throw new Error(e.detail || `Model ${modelA} failed`);
            }
            if (!resB.ok) {
                const e = await safeJson(resB);
                throw new Error(e.detail || `Model ${modelB} failed`);
            }

            const [resultA, resultB] = await Promise.all([resA.json(), resB.json()]);
            displayResults(resultA, resultB, modelA, modelB);
        } catch (error) {
            showError(error.message || 'An error occurred while processing your request');
            console.error('Error:', error);
        }
    }

    async function safeJson(res) {
        try { return await res.json(); } catch { return {}; }
    }

    function displayResults(left, right, leftKey, rightKey) {
        const leftName = prettyModelName(leftKey);
        const rightName = prettyModelName(rightKey);

        // derive fake probabilities consistently from API response
        const fakeA = left.is_real ? (1 - (left.score ?? left.confidence / 100)) : (left.score ?? left.confidence / 100);
        const fakeB = right.is_real ? (1 - (right.score ?? right.confidence / 100)) : (right.score ?? right.confidence / 100);
        const avgFake = (fakeA + fakeB) / 2;
        const avgIsReal = avgFake < 0.5;
        const avgConfidence = (avgIsReal ? (1 - avgFake) : avgFake) * 100;
        const avgRisk = avgIsReal ? 100 - avgConfidence : avgConfidence;

        const summary = {
            is_real: avgIsReal,
            confidence: Math.round(avgConfidence * 100) / 100,
            risk_rate: Math.round(avgRisk * 100) / 100
        };

        resultContent.innerHTML = `
            <h2 class="text-2xl font-semibold mb-4">Analysis Results</h2>
            <div class="grid grid-cols-1 gap-4">
                <div class="rounded-lg border p-4 bg-gray-50">
                    ${summaryCardHTML(summary)}
                </div>
                <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div class="rounded-lg border p-4">${resultCardHTML(left, leftName)}</div>
                    <div class="rounded-lg border p-4">${resultCardHTML(right, rightName)}</div>
                </div>
            </div>
            <button onclick="window.location.reload()" class="mt-6 w-full bg-blue-600 hover:bg-blue-700 text-white font-semibold py-2 px-4 rounded-lg transition-colors">
                Analyze Another File
            </button>
        `;

        setTimeout(() => {
            document.querySelectorAll('.h-4.rounded-full, .h-2\\.5.rounded-full').forEach(bar => {
                bar.style.transition = 'width 1s ease-in-out';
            });
        }, 100);
    }

    function prettyModelName(key) {
        const map = { wav2vec2: 'Wav2Vec2 (Transformers)', rf: 'Random Forest (MFCC)', keras: 'Keras Model' };
        return map[key] || key;
    }

    function resultCardHTML(result, title) {
        const isReal = result.is_real;
        const confidence = result.confidence;
        const riskRate = result.risk_rate;
        return `
            <div class="flex items-center justify-between mb-2">
                <h3 class="text-lg font-semibold">${title}</h3>
                <span class="px-3 py-1 rounded-full font-semibold ${isReal ? 'bg-green-100 text-green-800' : 'bg-red-100 text-red-800'}">
                    ${isReal ? 'Real' : 'Fake'}
                </span>
            </div>
            <div class="w-full bg-gray-200 rounded-full h-4">
                <div class="h-4 rounded-full ${isReal ? 'bg-green-500' : 'bg-red-500'}" style="width: ${confidence}%;"></div>
            </div>
            <div class="flex justify-between text-sm text-gray-600 mt-1">
                <span>0%</span>
                <span>Confidence: ${confidence}%</span>
                <span>100%</span>
            </div>
            <div class="mt-3 p-3 rounded-lg ${riskRate > 70 ? 'bg-red-50' : riskRate > 30 ? 'bg-yellow-50' : 'bg-green-50'}">
                <div class="flex justify-between items-center mb-1">
                    <span class="font-medium">Risk Level:</span>
                    <span class="font-semibold ${riskRate > 70 ? 'text-red-700' : riskRate > 30 ? 'text-yellow-700' : 'text-green-700'}">
                        ${riskRate > 70 ? 'High' : riskRate > 30 ? 'Medium' : 'Low'}
                    </span>
                </div>
                <div class="w-full bg-gray-200 rounded-full h-2.5">
                    <div class="h-2.5 rounded-full ${riskRate > 70 ? 'bg-red-500' : riskRate > 30 ? 'bg-yellow-500' : 'bg-green-500'}" style="width: ${riskRate}%;"></div>
                </div>
            </div>
        `;
    }

    function summaryCardHTML(summary) {
        const isReal = summary.is_real;
        const confidence = summary.confidence;
        const riskRate = summary.risk_rate;
        return `
            <div class="flex items-center justify-between mb-2">
                <h3 class="text-xl font-semibold">Average Result</h3>
                <span class="px-3 py-1 rounded-full font-semibold ${isReal ? 'bg-green-100 text-green-800' : 'bg-red-100 text-red-800'}">
                    ${isReal ? 'Real' : 'Fake'}
                </span>
            </div>
            <div class="w-full bg-gray-200 rounded-full h-4">
                <div class="h-4 rounded-full ${isReal ? 'bg-green-600' : 'bg-red-600'}" style="width: ${confidence}%;"></div>
            </div>
            <div class="flex justify-between text-sm text-gray-600 mt-1">
                <span>0%</span>
                <span>Confidence: ${confidence}%</span>
                <span>100%</span>
            </div>
            <div class="mt-3 p-3 rounded-lg ${riskRate > 70 ? 'bg-red-50' : riskRate > 30 ? 'bg-yellow-50' : 'bg-green-50'}">
                <div class="flex justify-between items-center mb-1">
                    <span class="font-medium">Risk Level:</span>
                    <span class="font-semibold ${riskRate > 70 ? 'text-red-700' : riskRate > 30 ? 'text-yellow-700' : 'text-green-700'}">
                        ${riskRate > 70 ? 'High' : riskRate > 30 ? 'Medium' : 'Low'}
                    </span>
                </div>
                <div class="w-full bg-gray-200 rounded-full h-2.5">
                    <div class="h-2.5 rounded-full ${riskRate > 70 ? 'bg-red-500' : 'bg-yellow-500'} ${riskRate <= 30 ? 'bg-green-500' : ''}" style="width: ${riskRate}%;"></div>
                </div>
            </div>
        `;
    }

    function showError(message) {
        errorDiv.textContent = message;
        errorDiv.classList.remove('hidden');
        resultDiv.classList.add('hidden');
    }

    function hideError() {
        errorDiv.textContent = '';
        errorDiv.classList.add('hidden');
    }
});
