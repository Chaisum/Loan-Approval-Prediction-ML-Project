document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('loanForm');
    const resultBox = document.getElementById('resultBox');
    const submitBtn = document.getElementById('submitBtn');
    const resetBtn = document.getElementById('resetBtn');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        // Loading state
        const btnText = submitBtn.querySelector('span');
        const originalText = btnText.textContent;
        btnText.textContent = 'Analyzing...';
        submitBtn.style.opacity = '0.7';
        submitBtn.disabled = true;

        // Gather data
        const formData = new FormData(form);
        const data = Object.fromEntries(formData.entries());

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(data)
            });

            const result = await response.json();

            if (result.status === 'success') {
                showResults(result);
            } else {
                alert('Error: ' + result.message);
                resetButton(btnText, originalText);
            }
        } catch (error) {
            console.error('Error:', error);
            alert('Failed to connect to the prediction server.');
            resetButton(btnText, originalText);
        }
    });

    resetBtn.addEventListener('click', () => {
        resultBox.classList.remove('active');
        setTimeout(() => {
            resultBox.classList.add('hidden');
            form.style.display = 'block';
            
            // Re-animate form
            form.style.opacity = '0';
            form.style.animation = 'fadeIn 0.5s forwards';
            
            // Reset button
            const btnText = submitBtn.querySelector('span');
            resetButton(btnText, 'Evaluate Application');
        }, 300); // Wait for fade out
    });

    function showResults(result) {
        // Hide form, show results
        form.style.display = 'none';
        resultBox.classList.remove('hidden');
        
        // Short delay to allow display:block to apply before animating opacity
        setTimeout(() => {
            resultBox.classList.add('active');
            
            const icon = document.getElementById('resultIcon');
            const title = document.getElementById('resultTitle');
            const rejectFill = document.getElementById('rejectionFill');
            const approveFill = document.getElementById('approvalFill');
            const rejectVal = document.getElementById('rejectionVal');
            const approveVal = document.getElementById('approvalVal');

            // Set probabilities
            const approveProb = (result.approval_probability * 100).toFixed(1);
            const rejectProb = (result.rejection_probability * 100).toFixed(1);

            // Animate progress bar widths
            setTimeout(() => {
                rejectFill.style.width = `${rejectProb}%`;
                approveFill.style.width = `${approveProb}%`;
            }, 100);

            rejectVal.textContent = `${rejectProb}%`;
            approveVal.textContent = `${approveProb}%`;

            if (result.prediction === 1) {
                icon.className = 'result-icon approved';
                icon.innerHTML = '<i class="ph ph-check-circle"></i>';
                title.textContent = 'Loan Approved!';
                title.style.color = 'var(--success)';
            } else {
                icon.className = 'result-icon rejected';
                icon.innerHTML = '<i class="ph ph-x-circle"></i>';
                title.textContent = 'Loan Rejected';
                title.style.color = 'var(--danger)';
            }
        }, 50);
    }

    function resetButton(btnText, originalText) {
        btnText.textContent = originalText;
        submitBtn.style.opacity = '1';
        submitBtn.disabled = false;
    }
});
