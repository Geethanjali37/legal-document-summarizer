// Character counter and file handling
const textInput = document.getElementById('text-input');
const charCount = document.getElementById('char-count');
const pdfUpload = document.getElementById('pdf-upload');
const fileInfo = document.getElementById('file-info');
const fileName = document.getElementById('file-name');

textInput.addEventListener('input', function() {
    charCount.textContent = this.value.length;
    // Clear PDF selection when text is entered
    if (this.value.trim()) {
        pdfUpload.value = '';
        fileInfo.style.display = 'none';
    }
});

// Handle PDF file selection
pdfUpload.addEventListener('change', function(e) {
    const file = e.target.files[0];
    if (file) {
        if (file.type !== 'application/pdf') {
            showError('Please select a valid PDF file.');
            pdfUpload.value = '';
            fileInfo.style.display = 'none';
            return;
        }
        fileName.textContent = file.name + ' (' + (file.size / 1024).toFixed(2) + ' KB)';
        fileInfo.style.display = 'block';
        // Clear text input when PDF is selected
        textInput.value = '';
        charCount.textContent = '0';
    } else {
        fileInfo.style.display = 'none';
    }
});

// Main summarization function
async function summarize() {
    const pdfFile = pdfUpload.files[0];
    const text = textInput.value.trim();
    const topK = parseInt(document.getElementById('top-k').value);
    const useLegalBERT = document.getElementById('use-legal-bert').checked;

    // Validation
    if (!text && !pdfFile) {
        showError('Please enter text or upload a PDF file to summarize.');
        return;
    }

    if (text && text.length > 50000) {
        showError('Text is too long. Maximum 50,000 characters allowed.');
        return;
    }

    // Show loading, hide results and error
    document.getElementById('loading').style.display = 'flex';
    document.getElementById('results').style.display = 'none';
    document.getElementById('error').style.display = 'none';
    document.getElementById('summarize-btn').disabled = true;

    try {
        let response;
        
        if (pdfFile) {
            // Upload PDF file
            const formData = new FormData();
            formData.append('pdf', pdfFile);
            formData.append('top_k_sent', topK);
            formData.append('use_legal_bert', useLegalBERT);
            
            response = await fetch('/summarize-pdf', {
                method: 'POST',
                body: formData
            });
        } else {
            // Use text input
            response = await fetch('/summarize', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    text: text,
                    top_k_sent: topK,
                    use_legal_bert: useLegalBERT
                })
            });
        }

        const data = await response.json();
        
        // Debug: Log the response
        console.log('API Response received:', data);
        console.log('Summary value:', data.summary);
        console.log('Summary type:', typeof data.summary);
        console.log('Summary length:', data.summary ? data.summary.length : 'undefined');

        if (data.success) {
            // Display extracted text from PDF if available
            const extractedTextSection = document.getElementById('extracted-text-section');
            const extractedTextBox = document.getElementById('extracted-text-box');
            if (data.extracted_text && pdfFile) {
                // Show extracted text section for PDF uploads
                extractedTextBox.textContent = data.extracted_text;
                extractedTextSection.style.display = 'block';
            } else {
                // Hide for text input
                extractedTextSection.style.display = 'none';
            }

            // Display results - ensure summary is visible
            const summaryBox = document.getElementById('summary-box');
            console.log('Summary box element:', summaryBox);
            console.log('Summary data:', data.summary);
            
            if (summaryBox) {
                // Clear any previous content
                summaryBox.innerHTML = '';
                
                if (data.summary && typeof data.summary === 'string' && data.summary.trim().length > 0) {
                    // Set the summary text - use innerHTML to preserve any formatting
                    summaryBox.textContent = data.summary;
                    // Ensure it's visible with explicit styles
                    summaryBox.style.display = 'block';
                    summaryBox.style.visibility = 'visible';
                    summaryBox.style.opacity = '1';
                    summaryBox.style.minHeight = '50px';
                    summaryBox.style.color = '#333';
                    summaryBox.style.backgroundColor = 'white';
                    summaryBox.style.padding = '20px';
                    console.log('✓ Summary displayed successfully. Length:', data.summary.length);
                    console.log('Summary preview:', data.summary.substring(0, 100) + '...');
                } else {
                    summaryBox.innerHTML = '<em style="color: #c33;">⚠ No summary was generated. Please try again or check the console for errors.</em>';
                    summaryBox.style.display = 'block';
                    summaryBox.style.visibility = 'visible';
                    summaryBox.style.minHeight = '50px';
                    console.warn('⚠ Summary is empty or undefined');
                    console.warn('Full response data:', JSON.stringify(data, null, 2));
                }
            } else {
                console.error('❌ Summary box element not found in DOM!');
                const allSummaryElements = document.querySelectorAll('[id*="summary"]');
                console.error('Available summary-related elements:', allSummaryElements);
            }
            
            // Display stats with null checks
            const originalLengthEl = document.getElementById('original-length');
            const summaryLengthEl = document.getElementById('summary-length');
            const compressionRatioEl = document.getElementById('compression-ratio');
            
            if (originalLengthEl && data.original_length !== undefined) {
                originalLengthEl.textContent = data.original_length.toLocaleString();
            }
            if (summaryLengthEl && data.summary_length !== undefined) {
                summaryLengthEl.textContent = data.summary_length.toLocaleString();
            }
            if (compressionRatioEl && data.compression_ratio) {
                compressionRatioEl.textContent = data.compression_ratio;
            }

            // Display extracted sentences
            const extractedDiv = document.getElementById('extracted-sentences');
            if (data.extracted_sentences && data.extracted_sentences.length > 0) {
                const ol = document.createElement('ol');
                data.extracted_sentences.forEach(sent => {
                    const li = document.createElement('li');
                    li.textContent = sent;
                    ol.appendChild(li);
                });
                extractedDiv.innerHTML = '';
                extractedDiv.appendChild(ol);
            } else {
                extractedDiv.innerHTML = '<p class="empty-state">No sentences extracted.</p>';
            }

            // Show results section
            const resultsDiv = document.getElementById('results');
            if (resultsDiv) {
                resultsDiv.style.display = 'flex';
                console.log('Results section displayed');
            }
            
            // Ensure summary section is visible (find parent result-section)
            const summaryBoxEl = document.getElementById('summary-box');
            if (summaryBoxEl) {
                const summarySection = summaryBoxEl.closest('.result-section');
                if (summarySection) {
                    summarySection.style.display = 'block';
                    summarySection.style.visibility = 'visible';
                }
            }
            
            // Display explanations if available
            if (data.explanations) {
                displayExplanations(data.explanations);
            } else {
                document.getElementById('explanation-section').style.display = 'none';
            }
            
            // Scroll to results
            document.getElementById('results').scrollIntoView({ behavior: 'smooth', block: 'start' });
        } else {
            showError(data.error || 'An error occurred during summarization.');
        }
    } catch (error) {
        showError('Network error: ' + error.message);
    } finally {
        document.getElementById('loading').style.display = 'none';
        document.getElementById('summarize-btn').disabled = false;
    }
}

// Error display function
function showError(message) {
    const errorDiv = document.getElementById('error');
    errorDiv.textContent = '❌ Error: ' + message;
    errorDiv.style.display = 'block';
    errorDiv.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// Allow Enter key to trigger summarization (Ctrl+Enter)
textInput.addEventListener('keydown', function(e) {
    if (e.ctrlKey && e.key === 'Enter') {
        summarize();
    }
});

// Chart variables
let limeChart = null;
let shapChart = null;

// Explanation tab switching
function showExplanationTab(tab) {
    // Update tab buttons
    document.querySelectorAll('.tab-button').forEach((btn) => {
        btn.classList.remove('active');
        const buttonText = btn.textContent.trim().toLowerCase();
        if ((tab === 'lime' && buttonText.includes('lime')) || (tab === 'shap' && buttonText.includes('shap'))) {
            btn.classList.add('active');
        }
    });

    // Update content
    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.remove('active');
    });
    const targetContent = document.getElementById(tab + '-content');
    if (targetContent) {
        targetContent.classList.add('active');
    }
}

// Create bar chart for LIME/SHAP visualizations
function createBarChart(canvasId, data, labels, title, color) {
    const ctx = document.getElementById(canvasId);
    if (ctx) {
        // Destroy existing chart if it exists
        if (canvasId === 'lime-chart' && limeChart) {
            limeChart.destroy();
        }
        if (canvasId === 'shap-chart' && shapChart) {
            shapChart.destroy();
        }

        const chart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: title,
                    data: data,
                    backgroundColor: data.map(val => {
                        if (val >= 0.7) return 'rgba(76, 175, 80, 0.7)';
                        if (val >= 0.4) return 'rgba(255, 152, 0, 0.7)';
                        return 'rgba(158, 158, 158, 0.7)';
                    }),
                    borderColor: data.map(val => {
                        if (val >= 0.7) return 'rgba(76, 175, 80, 1)';
                        if (val >= 0.4) return 'rgba(255, 152, 0, 1)';
                        return 'rgba(158, 158, 158, 1)';
                    }),
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 1.0,
                        title: {
                            display: true,
                            text: 'Importance Score'
                        }
                    },
                    x: {
                        title: {
                            display: true,
                            text: 'Sentence Index'
                        }
                    }
                },
                plugins: {
                    legend: {
                        display: false
                    },
                    title: {
                        display: true,
                        text: title
                    }
                }
            }
        });

        if (canvasId === 'lime-chart') {
            limeChart = chart;
        } else if (canvasId === 'shap-chart') {
            shapChart = chart;
        }

        return chart;
    }
}

// Display sentence list with importance scores
function displaySentenceList(containerId, explanations, scoreType) {
    const container = document.getElementById(containerId);
    container.innerHTML = '';

    // Sort by score (descending)
    const sorted = [...explanations].sort((a, b) => {
        const scoreA = scoreType === 'lime' ? a.lime_score : a.shap_value;
        const scoreB = scoreType === 'lime' ? b.lime_score : b.shap_value;
        return scoreB - scoreA;
    });

    sorted.forEach(item => {
        const score = scoreType === 'lime' ? item.lime_score : item.shap_value;
        const div = document.createElement('div');
        
        let importanceClass = 'low-importance';
        let scoreClass = 'score-low';
        if (score >= 0.7) {
            importanceClass = 'high-importance';
            scoreClass = 'score-high';
        } else if (score >= 0.4) {
            importanceClass = 'medium-importance';
            scoreClass = 'score-medium';
        }

        div.className = `sentence-item ${importanceClass}`;
        div.innerHTML = `
            <div style="display: flex; justify-content: space-between; align-items: start;">
                <div style="flex: 1;">
                    <strong>Sentence ${item.index + 1}:</strong>
                    <span class="sentence-score ${scoreClass}">${(score * 100).toFixed(1)}%</span>
                    <p style="margin-top: 5px; margin-bottom: 0;">${item.sentence}</p>
                </div>
            </div>
        `;
        container.appendChild(div);
    });
}

// Display LIME and SHAP explanations
function displayExplanations(explanations) {
    if (!explanations || !explanations.lime_scores) {
        return;
    }

    const explanationSection = document.getElementById('explanation-section');
    explanationSection.style.display = 'block';

    const limeData = explanations.lime_scores;
    const shapData = explanations.shap_values;

    // Prepare chart data (top 20 sentences)
    const topLime = [...limeData].sort((a, b) => b.lime_score - a.lime_score).slice(0, 20);
    const topShap = [...shapData].sort((a, b) => b.shap_value - a.shap_value).slice(0, 20);

    // Create LIME chart
    createBarChart(
        'lime-chart',
        topLime.map(item => item.lime_score),
        topLime.map((item, idx) => `S${item.index + 1}`),
        'LIME: Top 20 Most Important Sentences',
        '#667eea'
    );

    // Create SHAP chart
    createBarChart(
        'shap-chart',
        topShap.map(item => item.shap_value),
        topShap.map((item, idx) => `S${item.index + 1}`),
        'SHAP: Top 20 Most Contributing Sentences',
        '#764ba2'
    );

    // Display sentence lists
    displaySentenceList('lime-sentences', limeData, 'lime');
    displaySentenceList('shap-sentences', shapData, 'shap');

    // Scroll to explanations
    explanationSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

