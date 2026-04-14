// Global variables
let authToken = localStorage.getItem('authToken');
let persons = [];
let departments = [];

// Initialize app
document.addEventListener('DOMContentLoaded', function() {
    if (authToken) {
        showMainSection();
        loadData();
    } else {
        showLogin();
    }
    
    // Event listeners
    document.getElementById('loginForm').addEventListener('submit', handleLogin);
    document.getElementById('personForm').addEventListener('submit', handlePersonSubmit);
    document.getElementById('recognitionForm').addEventListener('submit', handleRecognition);
    document.getElementById('threshold').addEventListener('input', updateThresholdValue);
});

// Show login section
function showLogin() {
    document.getElementById('loginSection').style.display = 'flex';
    document.getElementById('mainSection').style.display = 'none';
}

// Show main section
function showMainSection() {
    document.getElementById('loginSection').style.display = 'none';
    document.getElementById('mainSection').style.display = 'block';
}

// Handle login
async function handleLogin(e) {
    e.preventDefault();
    
    const username = document.getElementById('username').value;
    const password = document.getElementById('password').value;
    
    try {
        const response = await fetch('/auth/login', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ username, password })
        });
        
        if (response.ok) {
            const data = await response.json();
            authToken = data.access_token;
            localStorage.setItem('authToken', authToken);
            showMainSection();
            loadData();
        } else {
            showError('Login xatolik yuz berdi');
        }
    } catch (error) {
        showError('Xatolik: ' + error.message);
    }
}

// Load data
async function loadData() {
    await Promise.all([
        loadDepartments(),
        loadPersons(),
        loadStats()
    ]);
}

// Load departments
async function loadDepartments() {
    try {
        const response = await fetch('/departments/tree', {
            headers: {
                'Authorization': `Bearer ${authToken}`
            }
        });
        
        if (response.ok) {
            departments = await response.json();
            populateDepartmentSelect();
        }
    } catch (error) {
        console.error('Departments load error:', error);
    }
}

// Populate department select
function populateDepartmentSelect() {
    const select = document.getElementById('department');
    select.innerHTML = '<option value="">Tanlang</option>';
    
    function addDepartments(deptList, level = 0) {
        deptList.forEach(dept => {
            const option = document.createElement('option');
            option.value = dept.id;
            option.textContent = '  '.repeat(level) + dept.name;
            select.appendChild(option);
            
            if (dept.children && dept.children.length > 0) {
                addDepartments(dept.children, level + 1);
            }
        });
    }
    
    addDepartments(departments);
}

// Load persons
async function loadPersons() {
    try {
        const response = await fetch('/persons', {
            headers: {
                'Authorization': `Bearer ${authToken}`
            }
        });
        
        if (response.ok) {
            persons = await response.json();
            populatePersonsTable();
        }
    } catch (error) {
        console.error('Persons load error:', error);
    }
}

// Populate persons table
function populatePersonsTable() {
    const tbody = document.getElementById('personsTable');
    tbody.innerHTML = '';
    
    persons.forEach(person => {
        const row = document.createElement('tr');
        row.innerHTML = `
            <td>${person.id}</td>
            <td>${person.jshshir}</td>
            <td>${person.last_name} ${person.first_name} ${person.middle_name}</td>
            <td>${person.department_name || '-'}</td>
            <td>${person.position}</td>
            <td>${person.image_count}</td>
            <td>
                <span class="badge ${person.is_active ? 'bg-success' : 'bg-danger'}">
                    ${person.is_active ? 'Faol' : 'Nofaol'}
                </span>
            </td>
        `;
        tbody.appendChild(row);
    });
}

// Load statistics
async function loadStats() {
    try {
        const response = await fetch('/faces/stats', {
            headers: {
                'Authorization': `Bearer ${authToken}`
            }
        });
        
        if (response.ok) {
            const stats = await response.json();
            populateStats(stats);
        }
    } catch (error) {
        console.error('Stats load error:', error);
    }
}

// Populate statistics
function populateStats(stats) {
    const content = document.getElementById('statsContent');
    content.innerHTML = `
        <div class="row">
            <div class="col-md-6">
                <div class="stats-card">
                    <div class="stats-number">${stats.total_persons}</div>
                    <div class="stats-label">Jami shaxslar</div>
                </div>
            </div>
            <div class="col-md-6">
                <div class="stats-card">
                    <div class="stats-number">${stats.active_persons}</div>
                    <div class="stats-label">Faol shaxslar</div>
                </div>
            </div>
        </div>
        <div class="row">
            <div class="col-md-6">
                <div class="stats-card">
                    <div class="stats-number">${stats.total_embeddings}</div>
                    <div class="stats-label">Jami embeddings</div>
                </div>
            </div>
            <div class="col-md-6">
                <div class="stats-card">
                    <div class="stats-number">${stats.faiss_vectors}</div>
                    <div class="stats-label">FAISS vektorlar</div>
                </div>
            </div>
        </div>
    `;
}

// Handle person submit
async function handlePersonSubmit(e) {
    e.preventDefault();
    
    const formData = new FormData();
    formData.append('jshshir', document.getElementById('jshshir').value);
    formData.append('first_name', document.getElementById('firstName').value);
    formData.append('last_name', document.getElementById('lastName').value);
    formData.append('middle_name', document.getElementById('middleName').value);
    formData.append('birth_date', document.getElementById('birthDate').value);
    formData.append('gender', document.getElementById('gender').value);
    formData.append('department_id', document.getElementById('department').value);
    formData.append('position', document.getElementById('position').value);
    formData.append('rank', document.getElementById('rank').value);
    
    // Add images
    const imageFiles = document.getElementById('personImages').files;
    for (let file of imageFiles) {
        formData.append('images', file);
    }
    
    try {
        // First create person
        const personData = {
            jshshir: formData.get('jshshir'),
            first_name: formData.get('first_name'),
            last_name: formData.get('last_name'),
            middle_name: formData.get('middle_name'),
            birth_date: formData.get('birth_date'),
            gender: formData.get('gender'),
            department_id: parseInt(formData.get('department_id')),
            position: formData.get('position'),
            rank: formData.get('rank')
        };
        
        const personResponse = await fetch('/persons', {
            method: 'POST',
            headers: {
                'Authorization': `Bearer ${authToken}`,
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(personData)
        });
        
        if (personResponse.ok) {
            const person = await personResponse.json();
            
            // If images provided, upload them
            if (imageFiles.length > 0) {
                const uploadFormData = new FormData();
                for (let file of imageFiles) {
                    uploadFormData.append('images', file);
                }
                
                const uploadResponse = await fetch(`/persons/${person.id}/images`, {
                    method: 'POST',
                    headers: {
                        'Authorization': `Bearer ${authToken}`
                    },
                    body: uploadFormData
                });
                
                if (uploadResponse.ok) {
                    showSuccess('Shaxs muvaffaqiyatli qo\'shildi va rasmlar yuklandi');
                } else {
                    showSuccess('Shaxs qo\'shildi, lekin rasmlar yuklanmadi');
                }
            } else {
                showSuccess('Shaxs muvaffaqiyatli qo\'shildi');
            }
            
            // Reset form
            document.getElementById('personForm').reset();
            
            // Reload data
            await loadData();
        } else {
            const error = await personResponse.json();
            showError('Xatolik: ' + (error.detail || 'Shaxs qo\'shib bo\'lmadi'));
        }
    } catch (error) {
        showError('Xatolik: ' + error.message);
    }
}

// Handle recognition
async function handleRecognition(e) {
    e.preventDefault();
    
    const fileInput = document.getElementById('recognitionImage');
    const threshold = document.getElementById('threshold').value;
    
    if (!fileInput.files[0]) {
        showError('Iltimos, rasm tanlang');
        return;
    }
    
    const formData = new FormData();
    formData.append('image', fileInput.files[0]);
    formData.append('threshold', threshold);
    
    try {
        const response = await fetch('/faces/recognize', {
            method: 'POST',
            headers: {
                'Authorization': `Bearer ${authToken}`
            },
            body: formData
        });
        
        if (response.ok) {
            const result = await response.json();
            displayRecognitionResult(result);
        } else {
            const error = await response.json();
            showError('Xatolik: ' + (error.detail || 'Aniqlash amalga oshmadi'));
        }
    } catch (error) {
        showError('Xatolik: ' + error.message);
    }
}

// Display recognition result
function displayRecognitionResult(result) {
    const resultDiv = document.getElementById('recognitionResult');
    const contentDiv = document.getElementById('resultContent');
    
    if (result.recognized) {
        contentDiv.innerHTML = `
            <div class="alert alert-success">
                <strong>Shaxs aniqlandi!</strong><br>
                <strong>F.I.O.:</strong> ${result.full_name}<br>
                <strong>ID:</strong> ${result.person_id}<br>
                <strong>O'xshashlik:</strong> ${(result.similarity * 100).toFixed(1)}%<br>
                <strong>Ishonch:</strong> ${(result.confidence * 100).toFixed(1)}%
            </div>
        `;
    } else {
        contentDiv.innerHTML = `
            <div class="alert alert-warning">
                <strong>${result.message}</strong><br>
                ${result.similarity ? `Eng yuqori o'xshashlik: ${(result.similarity * 100).toFixed(1)}%` : ''}
            </div>
        `;
    }
    
    resultDiv.style.display = 'block';
    resultDiv.classList.add('recognition-result');
}

// Update threshold value display
function updateThresholdValue() {
    const value = document.getElementById('threshold').value;
    document.getElementById('thresholdValue').textContent = value;
}

// Show success message
function showSuccess(message) {
    alert('Muvaffaqiyatli: ' + message);
}

// Show error message
function showError(message) {
    alert('Xatolik: ' + message);
}

// Logout function
function logout() {
    localStorage.removeItem('authToken');
    authToken = null;
    showLogin();
}
