async function analyzeNews() {
    const text = document.getElementById('newsInput').value;
    const btn = document.getElementById('predictBtn');
    const resultContainer = document.getElementById('resultContainer');
    const predictionText = document.getElementById('predictionText');
    const confidenceText = document.getElementById('confidenceText');
    const bar = document.getElementById('confidenceBar');
    
    if(!text.trim()) { 
        alert("Please paste some news article text!"); 
        return; 
    }

    // UI Feedback
    btn.innerText = "Analyzing...";
    btn.disabled = true;
    resultContainer.classList.add('hidden');

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ news: text })
        });
        
        if (!response.ok) throw new Error('Server unreachable');

        const data = await response.json();
        
        // Check if the backend sent an actual error
        if (data.result === "Error") {
            predictionText.innerText = "Processing Error";
            confidenceText.innerText = data.message || "Check your terminal logs.";
            bar.style.width = "0%";
            bar.className = "progress"; // Reset color
        } else {
            // Success Path
            predictionText.innerText = data.result;
            confidenceText.innerText = `Confidence: ${data.confidence}%`;
            
            bar.style.width = data.confidence + "%";
            // Set color based on result
            bar.className = data.result === "REAL" ? "progress real-bg" : "progress fake-bg";
        }

        // Reveal the box
        resultContainer.classList.remove('hidden');

    } catch (error) {
        console.error("Error:", error);
        alert("Could not connect to the backend. Is app.py running?");
    } finally {
        btn.innerText = "Analyze Article";
        btn.disabled = false;
    }
}