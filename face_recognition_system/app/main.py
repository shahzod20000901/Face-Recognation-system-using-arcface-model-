from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import logging
import os

from app.api.auth import router as auth_router
from app.api.persons import router as persons_router
from app.api.departments import router as departments_router
from app.api.faces import router as faces_router
from app.core.config import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Face Recognition System",
    description="Production-grade face recognition system using InsightFace and FAISS",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Setup templates
templates = Jinja2Templates(directory="templates")

# Include routers
app.include_router(auth_router)
app.include_router(persons_router)
app.include_router(departments_router)
app.include_router(faces_router)


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Main web interface - authentication handled by client-side JavaScript"""
    # Return main page - client-side JS will check localStorage for token
    return """
<!DOCTYPE html>
<html lang="uz">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Yuzni Aniqlash Tizimi</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.0/font/bootstrap-icons.css" rel="stylesheet">
    <style>
        .card { margin-bottom: 20px; }
        .table-responsive { max-height: 400px; overflow-y: auto; }
        .alert { margin-top: 10px; }
        video {
            border-radius: 8px;
            background: #000;
            width: 100%;
            max-height: 240px;
            object-fit: cover;
        }
        #capturedImagesGrid img {
            border: 2px solid #28a745;
        }
        .position-relative .badge {
            z-index: 10;
        }
    </style>
</head>
<body>
    <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
        <div class="container">
            <a class="navbar-brand" href="#">Yuzni Aniqlash Tizimi</a>
            <div class="navbar-nav ms-auto">
                <a class="nav-link" href="/docs">API Docs</a>
            </div>
        </div>
    </nav>

    <div class="container mt-4">
        <!-- Login Section -->
        <div id="loginSection" class="row justify-content-center">
            <div class="col-md-6">
                <div class="card">
                    <div class="card-header">
                        <h4>Tizimga Kirish</h4>
                    </div>
                    <div class="card-body">
                        <form id="loginForm">
                            <div class="mb-3">
                                <label for="username" class="form-label">Foydalanuvchi nomi</label>
                                <input type="text" class="form-control" id="username" value="admin" required>
                            </div>
                            <div class="mb-3">
                                <label for="password" class="form-label">Parol</label>
                                <input type="password" class="form-control" id="password" value="123456" required>
                            </div>
                            <button type="submit" class="btn btn-primary w-100">Kirish</button>
                        </form>
                        <div id="loginError" class="alert alert-danger" style="display: none;"></div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Main Application Section -->
        <div id="mainSection" style="display: none;">
            <div class="row">
                <!-- Left Panel - Person Management -->
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5>Shaxs Qo'shish</h5>
                        </div>
                        <div class="card-body">
                            <form id="personForm" enctype="multipart/form-data">
                                <div class="row">
                                    <div class="col-md-6">
                                        <div class="mb-3">
                                            <label for="jshshir" class="form-label">JSHSHIR</label>
                                            <input type="text" class="form-control" id="jshshir" maxlength="14" required>
                                        </div>
                                    </div>
                                    <div class="col-md-6">
                                        <div class="mb-3">
                                            <label for="gender" class="form-label">Jinsi</label>
                                            <select class="form-select" id="gender" required>
                                                <option value="">Tanlang</option>
                                                <option value="M">Erkak</option>
                                                <option value="F">Ayol</option>
                                            </select>
                                        </div>
                                    </div>
                                </div>
                                <div class="row">
                                    <div class="col-md-4">
                                        <div class="mb-3">
                                            <label for="firstName" class="form-label">Ismi</label>
                                            <input type="text" class="form-control" id="firstName" required>
                                        </div>
                                    </div>
                                    <div class="col-md-4">
                                        <div class="mb-3">
                                            <label for="lastName" class="form-label">Familiyasi</label>
                                            <input type="text" class="form-control" id="lastName" required>
                                        </div>
                                    </div>
                                    <div class="col-md-4">
                                        <div class="mb-3">
                                            <label for="middleName" class="form-label">Otasining ismi</label>
                                            <input type="text" class="form-control" id="middleName" required>
                                        </div>
                                    </div>
                                </div>
                                <div class="row">
                                    <div class="col-md-6">
                                        <div class="mb-3">
                                            <label for="birthDate" class="form-label">Tug'ilgan sana</label>
                                            <input type="date" class="form-control" id="birthDate" required>
                                        </div>
                                    </div>
                                    <div class="col-md-6">
                                        <div class="mb-3">
                                            <label for="department" class="form-label">Bo'lim</label>
                                            <select class="form-select" id="department" required>
                                                <option value="">Tanlang</option>
                                            </select>
                                        </div>
                                    </div>
                                </div>
                                <div class="row">
                                    <div class="col-md-6">
                                        <div class="mb-3">
                                            <label for="position" class="form-label">Lavozim</label>
                                            <select class="form-select" id="position" required>
                                                <option value="">Tanlang</option>
                                                <option value="Direktor">Direktor</option>
                                                <option value="Direktor o'rinbosari">Direktor o'rinbosari</option>
                                                <option value="Bo'lim boshlig'i">Bo'lim boshlig'i</option>
                                                <option value="Bo'lim boshlig'i o'rinbosari">Bo'lim boshlig'i o'rinbosari</option>
                                                <option value="Bosh mutaxassis">Bosh mutaxassis</option>
                                                <option value="Yetakchi mutaxassis">Yetakchi mutaxassis</option>
                                                <option value="Katta mutaxassis">Katta mutaxassis</option>
                                                <option value="Mutaxassis">Mutaxassis</option>
                                                <option value="Kichik mutaxassis">Kichik mutaxassis</option>
                                                <option value="Injiner">Injiner</option>
                                                <option value="Injiner dasturchi">Injiner dasturchi</option>
                                                <option value="Menejer">Menejer</option>
                                                <option value="Buxgalter">Buxgalter</option>
                                                <option value="Ishchi">Ishchi</option>
                                                <option value="Boshqa">Boshqa</option>
                                            </select>
                                        </div>
                                    </div>
                                    <div class="col-md-6">
                                        <div class="mb-3">
                                            <label for="rank" class="form-label">Darajasi</label>
                                            <select class="form-select" id="rank" required>
                                                <option value="">Tanlang</option>
                                                <option value="1">1-darajali</option>
                                                <option value="2">2-darajali</option>
                                                <option value="3">3-darajali</option>
                                                <option value="4">4-darajali</option>
                                                <option value="5">5-darajali</option>
                                                <option value="Bosh mutaxassis">Bosh mutaxassis</option>
                                                <option value="Yetakchi mutaxassis">Yetakchi mutaxassis</option>
                                                <option value="Katta mutaxassis">Katta mutaxassis</option>
                                                <option value="Mutaxassis">Mutaxassis</option>
                                                <option value="Kichik mutaxassis">Kichik mutaxassis</option>
                                                <option value="Bosh injiner">Bosh injiner</option>
                                                <option value="Yetakchi injiner">Yetakchi injiner</option>
                                                <option value="Katta injiner">Katta injiner</option>
                                                <option value="Injiner">Injiner</option>
                                                <option value="Kichik injiner">Kichik injiner</option>
                                                <option value="Bosh xodim">Bosh xodim</option>
                                                <option value="Yetakchi xodim">Yetakchi xodim</option>
                                                <option value="Xodim">Xodim</option>
                                                <option value="Boshqa">Boshqa</option>
                                            </select>
                                        </div>
                                    </div>
                                </div>
                                <!-- Webcam for Person Registration -->
                                <div class="mb-3">
                                    <label class="form-label">Rasmlar (maks 10 ta)</label>

                                    <!-- Webcam Container -->
                                    <div id="personWebcamContainer" class="mb-2" style="display: none;">
                                        <div class="position-relative">
                                            <video id="personVideo" width="100%" height="200" autoplay playsinline></video>
                                            <canvas id="personCanvas" width="640" height="480" style="display: none;"></canvas>
                                            <div class="position-absolute top-0 start-0 m-1">
                                                <span class="badge bg-danger">LIVE</span>
                                            </div>
                                        </div>
                                        <div class="mt-2 d-flex gap-2">
                                            <button type="button" id="personCaptureBtn" class="btn btn-sm btn-danger">
                                                <i class="bi bi-camera"></i> Rasmga olish
                                            </button>
                                            <button type="button" id="personStopCamBtn" class="btn btn-sm btn-secondary">
                                                Kamerani o'chirish
                                            </button>
                                        </div>
                                    </div>

                                    <!-- Captured Images Preview -->
                                    <div id="capturedImagesContainer" class="mb-2" style="display: none;">
                                        <label class="form-label">Tasvirlangan rasmlar:</label>
                                        <small class="text-muted d-block mb-1">Rasmni bosish orqali asosiy rasmini tanlang:</small>
                                        <div id="capturedImagesGrid" class="d-flex flex-wrap gap-2"></div>
                                        <small class="text-muted d-block mt-1" id="capturedCount">0 ta rasm</small>
                                    </div>

                                    <!-- File Upload and Camera Buttons -->
                                    <div class="d-flex gap-2 mb-2">
                                        <button type="button" id="personStartCamBtn" class="btn btn-sm btn-info">
                                            <i class="bi bi-camera-video"></i> Kameradan olish
                                        </button>
                                        <label class="btn btn-sm btn-outline-secondary mb-0">
                                            <i class="bi bi-upload"></i> Fayl yuklash
                                            <input type="file" id="personImages" multiple accept="image/*" style="display: none;">
                                        </label>
                                    </div>

                                    <!-- File Upload Preview -->
                                    <div id="personFilePreview" class="small text-muted">Fayl tanlanmagan</div>
                                    <small class="text-muted">JPG/PNG format, maks 750 KB</small>
                                </div>

                                <button type="submit" class="btn btn-success w-100" id="submitPersonBtn">Shaxsni Qo'shish</button>
                            </form>
                            <!-- Progress bar for person addition -->
                            <div id="personProgress" class="mt-3" style="display: none;">
                                <div class="d-flex justify-content-between mb-1">
                                    <span>Jarayon davom etmoqda...</span>
                                    <span id="progressPercent">0%</span>
                                </div>
                                <div class="progress" style="height: 25px;">
                                    <div id="progressBar" class="progress-bar progress-bar-striped progress-bar-animated" 
                                         role="progressbar" style="width: 0%" aria-valuenow="0" aria-valuemin="0" aria-valuemax="100">
                                        Yuklanmoqda...
                                    </div>
                                </div>
                                <small class="text-muted mt-1 d-block">Rasmlar qayta ishlanmoqda, iltimos kuting...</small>
                            </div>
                            <div id="personResult" class="alert mt-3" style="display: none;"></div>
                        </div>
                    </div>
                </div>

                <!-- Right Panel - Face Recognition -->
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5>Yuzni Aniqlash</h5>
                        </div>
                        <div class="card-body">
                            <!-- Webcam Container -->
                            <div id="recognitionWebcamContainer" class="mb-3" style="display: none;">
                                <div class="position-relative">
                                    <video id="recognitionVideo" width="100%" height="240" autoplay playsinline></video>
                                    <canvas id="recognitionCanvas" width="640" height="480" style="display: none;"></canvas>
                                    <div class="position-absolute top-0 start-0 m-2">
                                        <span class="badge bg-danger">LIVE</span>
                                    </div>
                                </div>
                                <div class="mt-2 d-flex gap-2">
                                    <button type="button" id="recognitionCaptureBtn" class="btn btn-danger">
                                        <i class="bi bi-camera"></i> Rasmga olish
                                    </button>
                                    <button type="button" id="recognitionStopCamBtn" class="btn btn-secondary">
                                        Kamerani o'chirish
                                    </button>
                                </div>
                            </div>

                            <!-- Preview Container -->
                            <div id="recognitionPreviewContainer" class="mb-3" style="display: none;">
                                <img id="recognitionPreview" class="img-fluid rounded" style="max-height: 240px;">
                                <div class="mt-2">
                                    <button type="button" id="recognitionRetakeBtn" class="btn btn-warning">Qayta olish</button>
                                </div>
                            </div>

                            <form id="recognitionForm" enctype="multipart/form-data">
                                <div class="mb-3">
                                    <div class="d-flex gap-2 mb-2">
                                        <button type="button" id="recognitionStartCamBtn" class="btn btn-info">
                                            <i class="bi bi-camera-video"></i> Kamerani yoqish
                                        </button>
                                        <span class="text-muted align-self-center">yoki</span>
                                        <label class="btn btn-outline-secondary mb-0">
                                            <i class="bi bi-upload"></i> Fayl tanlash
                                            <input type="file" id="recognitionImage" accept="image/*" style="display: none;">
                                        </label>
                                    </div>
                                    <small class="text-muted" id="recognitionFileName">Fayl tanlanmagan</small>
                                </div>
                                <div class="mb-3">
                                    <label for="threshold" class="form-label">O'xshashlik chegarasi</label>
                                    <input type="range" class="form-range" id="threshold" min="0.1" max="1.0" step="0.1" value="0.6">
                                    <small class="text-muted">Qiymat: <span id="thresholdValue">0.6</span></small>
                                </div>
                                <button type="submit" class="btn btn-primary w-100" id="recognitionSubmitBtn" disabled>Aniqlash</button>
                            </form>

                            <div id="recognitionResult" class="mt-3" style="display: none;">
                                <div class="alert alert-info">
                                    <h6>Natija:</h6>
                                    <div id="resultContent"></div>
                                </div>
                            </div>
                        </div>
                    </div>

                    <!-- Statistics -->
                    <div class="card mt-3">
                        <div class="card-header">
                            <h5>Statistika</h5>
                        </div>
                        <div class="card-body">
                            <div id="statsContent">
                                <p>Statistika yuklanmoqda...</p>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Persons List -->
            <div class="row mt-4">
                <div class="col-12">
                    <div class="card">
                        <div class="card-header">
                            <h5>Shaxslar Ro'yxati</h5>
                        </div>
                        <div class="card-body">
                            <div class="table-responsive">
                                <table class="table table-striped">
                                    <thead>
                                        <tr>
                                            <th>ID</th>
                                            <th>JSHSHIR</th>
                                            <th>F.I.O.</th>
                                            <th>Bo'lim</th>
                                            <th>Lavozim</th>
                                            <th>Rasmlar soni</th>
                                            <th>Status</th>
                                        </tr>
                                    </thead>
                                    <tbody id="personsTable">
                                        <tr>
                                            <td colspan="7" class="text-center">Yuklanmoqda...</td>
                                        </tr>
                                    </tbody>
                                </table>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        let authToken = null;

        // Check for token in URL and localStorage on page load
        document.addEventListener('DOMContentLoaded', function() {
            // Check URL for token
            const urlParams = new URLSearchParams(window.location.search);
            const tokenFromUrl = urlParams.get('token');
            
            if (tokenFromUrl) {
                // Save token to localStorage
                localStorage.setItem('access_token', tokenFromUrl);
                // Remove token from URL (clean URL)
                window.history.replaceState({}, document.title, window.location.pathname);
            }
            
            // Get token from localStorage
            authToken = localStorage.getItem('access_token');
            
            if (authToken) {
                console.log('Token found, showing main section');
                document.getElementById('loginSection').style.display = 'none';
                document.getElementById('mainSection').style.display = 'block';
                // Load data
                loadDepartments();
                loadPersons();
                loadStats();
            } else {
                console.log('No token found, showing login section');
                window.location.href = '/auth/login';
                return;
            }
            
            console.log('DOM loaded');
            
            const loginForm = document.getElementById('loginForm');
            if (loginForm) {
                console.log('Login form found');
                loginForm.addEventListener('submit', async (e) => {
                    console.log('Login form submitted');
                    e.preventDefault();
                    const username = document.getElementById('username').value;
                    const password = document.getElementById('password').value;
                    
                    console.log('Login attempt:', { username, password });
                    
                    try {
                        const response = await fetch('/auth/login', {
                            method: 'POST',
                            headers: {
                                'Content-Type': 'application/json',
                            },
                            body: JSON.stringify({ username, password }),
                        });
                        
                        console.log('Response status:', response.status);
                        
                        if (response.ok) {
                            const data = await response.json();
                            console.log('Login successful:', data);
                            authToken = data.access_token;
                            localStorage.setItem('access_token', authToken);
                            console.log('Token stored, switching sections...');
                            
                            const loginSection = document.getElementById('loginSection');
                            const mainSection = document.getElementById('mainSection');
                            
                            console.log('Login section found:', !!loginSection);
                            console.log('Main section found:', !!mainSection);
                            
                            if (loginSection) {
                                loginSection.style.display = 'none';
                                console.log('Login section hidden');
                            }
                            if (mainSection) {
                                mainSection.style.display = 'block';
                                console.log('Main section shown');
                            }
                            
                            console.log('Loading data...');
                            loadDepartments();
                            loadPersons();
                            loadStats();
                        } else {
                            const error = await response.json();
                            console.log('Login failed:', error);
                            document.getElementById('loginError').textContent = 'Login failed: ' + error.detail;
                            document.getElementById('loginError').style.display = 'block';
                        }
                    } catch (error) {
                        console.log('Network error:', error);
                        document.getElementById('loginError').textContent = 'Network error: ' + error.message;
                        document.getElementById('loginError').style.display = 'block';
                    }
                });
            } else {
                console.error('Login form not found');
            }
        });

        // Check if response is unauthorized and redirect to login
        function handleAuthError(response) {
            if (response.status === 401) {
                console.log('Token expired or invalid, redirecting to login...');
                localStorage.removeItem('access_token');
                authToken = null;
                window.location.href = '/auth/login';
                return true;
            }
            return false;
        }

        // Load departments
        async function loadDepartments() {
            try {
                const response = await fetch('/departments/tree', {
                    headers: {
                        'Authorization': 'Bearer ' + authToken,
                    },
                });
                
                if (handleAuthError(response)) return;
                
                if (response.ok) {
                    const departments = await response.json();
                    const select = document.getElementById('department');
                    select.innerHTML = '<option value="">Tanlang</option>';
                    
                    function addDepartments(depts, level = 0) {
                        depts.forEach(dept => {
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
            } catch (error) {
                console.error('Departments loading error:', error);
            }
        }

        // Load persons
        async function loadPersons() {
            try {
                const response = await fetch('/persons/', {
                    headers: {
                        'Authorization': 'Bearer ' + authToken,
                    },
                });
                
                if (handleAuthError(response)) return;
                
                if (response.ok) {
                    const persons = await response.json();
                    const tbody = document.getElementById('personsTable');
                    tbody.innerHTML = '';
                    
                    persons.forEach(person => {
                        const row = document.createElement('tr');
                        row.innerHTML =
    '<td>' + person.id + '</td>' +
    '<td>' + person.jshshir + '</td>' +
    '<td>' + person.first_name + ' ' + person.last_name + ' ' + person.middle_name + '</td>' +
    '<td>' + (person.department_name || "Noma'lum") + '</td>' +
    '<td>' + person.position + '</td>' +
    '<td>' + person.image_count + '</td>' +
    '<td><span class="badge bg-' + (person.is_active ? 'success' : 'danger') + '">' +
        (person.is_active ? 'Active' : 'Inactive') +
    '</span></td>';
                        tbody.appendChild(row);
                    });
                }
            } catch (error) {
                console.error('Persons loading error:', error);
            }
        }

        // Load stats
        async function loadStats() {
            try {
                const response = await fetch('/faces/stats', {
                    headers: {
                        'Authorization': 'Bearer ' + authToken,
                    },
                });
                
                if (handleAuthError(response)) return;
                
                if (response.ok) {
                    const stats = await response.json();
                    document.getElementById('statsContent').innerHTML = `
                        <div class="row">
                            <div class="col-md-6">
                                <p><strong>Jami shaxslar:</strong> ${stats.total_persons}</p>
                                <p><strong>Aktiv shaxslar:</strong> ${stats.active_persons}</p>
                            </div>
                            <div class="col-md-6">
                                <p><strong>Jami embeddinglar:</strong> ${stats.total_embeddings}</p>
                                <p><strong>FAISS vektorlari:</strong> ${stats.faiss_vectors}</p>
                            </div>
                        </div>
                    `;
                }
            } catch (error) {
                console.error('Stats loading error:', error);
            }
        }

        // Add person
        document.getElementById('personForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            // Show progress bar and disable submit button
            const submitBtn = document.getElementById('submitPersonBtn');
            const progressDiv = document.getElementById('personProgress');
            const progressBar = document.getElementById('progressBar');
            const progressPercent = document.getElementById('progressPercent');
            const resultDiv = document.getElementById('personResult');
            
            submitBtn.disabled = true;
            submitBtn.innerHTML = '<span class="spinner-border spinner-border-sm" role="status" aria-hidden="true"></span> Qayta ishlanmoqda...';
            progressDiv.style.display = 'block';
            resultDiv.style.display = 'none';
            
            // Simulate progress (since we can't track actual server progress)
            let progress = 0;
            let progressInterval = null;
            progressInterval = setInterval(() => {
                progress += 5;
                if (progress > 90) progress = 90; // Cap at 90% until response
                progressBar.style.width = progress + '%';
                progressBar.setAttribute('aria-valuenow', progress);
                progressPercent.textContent = progress + '%';
            }, 500); // Update every 500ms
            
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

            // Add main image selection
            if (selectedMainImage !== null && selectedMainImageSource) {
                formData.append('main_image_index', selectedMainImage);
                formData.append('main_image_source', selectedMainImageSource);
            }

            // Add webcam captured images
            if (capturedImages.length > 0) {
                capturedImages.forEach((imgData, index) => {
                    const imageFile = dataURLtoFile(imgData, 'captured_' + index + '.jpg');
                    formData.append('images', imageFile);
                });
            }

            // Add file upload images
            const images = document.getElementById('personImages').files;
            for (let i = 0; i < images.length; i++) {
                formData.append('images', images[i]);
            }

            // Check if any images provided
            if (capturedImages.length === 0 && images.length === 0) {
                alert('Iltimos, kameredan rasm oling yoki fayl yuklang');
                return;
            }

            try {
                const response = await fetch('/persons/', {
                    method: 'POST',
                    headers: {
                        'Authorization': 'Bearer ' + authToken,
                    },
                    body: formData,
                });
                
                // Complete progress to 100%
                progressBar.style.width = '100%';
                progressBar.setAttribute('aria-valuenow', 100);
                progressPercent.textContent = '100%';
                progressBar.classList.remove('progress-bar-animated');
                progressBar.textContent = 'Tayyor!';
                
                if (handleAuthError(response)) return;
                if (response.ok) {
                    const result = await response.json();
                    resultDiv.className = 'alert alert-success';
                    resultDiv.textContent = 'Shaxs muvaffaqiyatli qoshildi! (ID: ' + result.id + ', Rasmlar: ' + result.image_count + ')';
                    resultDiv.style.display = 'block';

                    // Reset form and captured images
                    document.getElementById('personForm').reset();
                    capturedImages = [];
                    capturedImagesGrid.innerHTML = '';
                    capturedImagesContainer.style.display = 'none';
                    capturedCount.textContent = '0 ta rasm';
                    personFilePreview.textContent = 'Fayl tanlanmagan';

                    // Stop webcam if active
                    if (personStream) {
                        personStream.getTracks().forEach(track => track.stop());
                        personStream = null;
                    }
                    personWebcamContainer.style.display = 'none';
                    personStartCamBtn.style.display = 'inline-block';

                    loadPersons();
                    loadStats();
                } else {
                    const error = await response.json();
                    resultDiv.className = 'alert alert-danger';
                    resultDiv.textContent = 'Xatolik: ' + (error.detail || 'Nomalum xatolik');
                    resultDiv.style.display = 'block';
                }
            } catch (error) {
                const resultDiv = document.getElementById('personResult');
                resultDiv.className = 'alert alert-danger';
                resultDiv.textContent = 'Tarmoq xatoligi: ' + error.message;
                resultDiv.style.display = 'block';
            } finally {
                // Always reset button and hide progress bar
                if (progressInterval) clearInterval(progressInterval);
                submitBtn.disabled = false;
                submitBtn.textContent = "Shaxsni Qo'shish";
                progressDiv.style.display = 'none';
            }
        });

        // ============================================
        // WEBCAM FUNCTIONALITY FOR RECOGNITION
        // ============================================
        let recognitionStream = null;
        let recognitionCapturedImage = null;

        const recognitionVideo = document.getElementById('recognitionVideo');
        const recognitionCanvas = document.getElementById('recognitionCanvas');
        const recognitionWebcamContainer = document.getElementById('recognitionWebcamContainer');
        const recognitionPreviewContainer = document.getElementById('recognitionPreviewContainer');
        const recognitionPreview = document.getElementById('recognitionPreview');
        const recognitionStartCamBtn = document.getElementById('recognitionStartCamBtn');
        const recognitionStopCamBtn = document.getElementById('recognitionStopCamBtn');
        const recognitionCaptureBtn = document.getElementById('recognitionCaptureBtn');
        const recognitionRetakeBtn = document.getElementById('recognitionRetakeBtn');
        const recognitionSubmitBtn = document.getElementById('recognitionSubmitBtn');
        const recognitionImageInput = document.getElementById('recognitionImage');
        const recognitionFileName = document.getElementById('recognitionFileName');

        // Start recognition webcam
        recognitionStartCamBtn.addEventListener('click', async () => {
            try {
                recognitionStream = await navigator.mediaDevices.getUserMedia({
                    video: { width: 640, height: 480, facingMode: 'user' }
                });
                recognitionVideo.srcObject = recognitionStream;
                recognitionWebcamContainer.style.display = 'block';
                recognitionPreviewContainer.style.display = 'none';
                recognitionStartCamBtn.style.display = 'none';
                recognitionFileName.textContent = 'Kamera yoqildi';
            } catch (err) {
                alert('Kamerani ishga tushirib bolmadi: ' + err.message);
            }
        });

        // Stop recognition webcam
        recognitionStopCamBtn.addEventListener('click', () => {
            if (recognitionStream) {
                recognitionStream.getTracks().forEach(track => track.stop());
                recognitionStream = null;
            }
            recognitionWebcamContainer.style.display = 'none';
            recognitionStartCamBtn.style.display = 'inline-block';
            recognitionFileName.textContent = 'Fayl tanlanmagan';
            recognitionSubmitBtn.disabled = true;
            recognitionCapturedImage = null;
        });

        // Capture photo for recognition
        recognitionCaptureBtn.addEventListener('click', () => {
            const context = recognitionCanvas.getContext('2d');
            context.drawImage(recognitionVideo, 0, 0, 640, 480);
            recognitionCapturedImage = recognitionCanvas.toDataURL('image/jpeg', 0.9);
            recognitionPreview.src = recognitionCapturedImage;
            recognitionPreviewContainer.style.display = 'block';
            recognitionWebcamContainer.style.display = 'none';
            recognitionSubmitBtn.disabled = false;
            recognitionFileName.textContent = 'Rasm kameradan olindi';

            // Stop stream after capture
            if (recognitionStream) {
                recognitionStream.getTracks().forEach(track => track.stop());
                recognitionStream = null;
            }
        });

        // Retake photo
        recognitionRetakeBtn.addEventListener('click', () => {
            recognitionPreviewContainer.style.display = 'none';
            recognitionWebcamContainer.style.display = 'block';
            recognitionStartCamBtn.style.display = 'none';
            recognitionSubmitBtn.disabled = true;
            recognitionCapturedImage = null;

            // Restart camera
            navigator.mediaDevices.getUserMedia({
                video: { width: 640, height: 480, facingMode: 'user' }
            }).then(stream => {
                recognitionStream = stream;
                recognitionVideo.srcObject = stream;
            });
        });

        // File input change for recognition
        recognitionImageInput.addEventListener('change', (e) => {
            const file = e.target.files[0];
            if (file) {
                recognitionFileName.textContent = 'Tanlangan: ' + file.name;
                recognitionSubmitBtn.disabled = false;
                recognitionPreview.src = URL.createObjectURL(file);
                recognitionPreviewContainer.style.display = 'block';
                recognitionWebcamContainer.style.display = 'none';
                recognitionStartCamBtn.style.display = 'inline-block';

                // Clear captured image to ensure file is used
                recognitionCapturedImage = null;

                // Stop any active stream
                if (recognitionStream) {
                    recognitionStream.getTracks().forEach(track => track.stop());
                    recognitionStream = null;
                }
            }
        });

        // ============================================
        // WEBCAM FUNCTIONALITY FOR PERSON REGISTRATION
        // ============================================
        let personStream = null;
        let capturedImages = [];

        const personVideo = document.getElementById('personVideo');
        const personCanvas = document.getElementById('personCanvas');
        const personWebcamContainer = document.getElementById('personWebcamContainer');
        const personStartCamBtn = document.getElementById('personStartCamBtn');
        const personStopCamBtn = document.getElementById('personStopCamBtn');
        const personCaptureBtn = document.getElementById('personCaptureBtn');
        const capturedImagesContainer = document.getElementById('capturedImagesContainer');
        const capturedImagesGrid = document.getElementById('capturedImagesGrid');
        const capturedCount = document.getElementById('capturedCount');
        const personImagesInput = document.getElementById('personImages');
        const personFilePreview = document.getElementById('personFilePreview');

        // Start person registration webcam
        personStartCamBtn.addEventListener('click', async () => {
            try {
                personStream = await navigator.mediaDevices.getUserMedia({
                    video: { width: 640, height: 480, facingMode: 'user' }
                });
                personVideo.srcObject = personStream;
                personWebcamContainer.style.display = 'block';
                personStartCamBtn.style.display = 'none';
            } catch (err) {
                alert('Kamerani ishga tushirib bolmadi: ' + err.message);
            }
        });

        // Stop person webcam
        personStopCamBtn.addEventListener('click', () => {
            if (personStream) {
                personStream.getTracks().forEach(track => track.stop());
                personStream = null;
            }
            personWebcamContainer.style.display = 'none';
            personStartCamBtn.style.display = 'inline-block';
        });

        // Capture photo for person registration
        personCaptureBtn.addEventListener('click', () => {
            if (capturedImages.length >= 10) {
                alert('Maksimum 10 ta rasm olish mumkin!');
                return;
            }

            const context = personCanvas.getContext('2d');
            context.drawImage(personVideo, 0, 0, 640, 480);
            const imageData = personCanvas.toDataURL('image/jpeg', 0.9);
            capturedImages.push(imageData);
            updateCapturedImagesPreview();
            capturedImagesContainer.style.display = 'block';
            capturedCount.textContent = capturedImages.length + ' ta rasm (kameradan)';
        });

        // Update captured images preview
        function updateCapturedImagesPreview() {
            capturedImagesGrid.innerHTML = '';
            capturedImages.forEach((imgData, index) => {
                const div = document.createElement('div');
                div.className = 'position-relative';

                const img = document.createElement('img');
                img.src = imgData;
                img.className = 'rounded';
                img.style.width = '80px';
                img.style.height = '60px';
                img.style.objectFit = 'cover';
                img.style.cursor = 'pointer';
                img.onclick = function() { selectMainImage(index, 'captured'); };

                const btn = document.createElement('button');
                btn.type = 'button';
                btn.className = 'btn btn-danger btn-sm position-absolute top-0 end-0';
                btn.style.padding = '0 4px';
                btn.style.fontSize = '10px';
                btn.textContent = '×';
                btn.onclick = function(e) { e.stopPropagation(); removeCapturedImage(index); };

                div.appendChild(img);
                div.appendChild(btn);
                capturedImagesGrid.appendChild(div);
            });
        }

        // Main image selection
        let selectedMainImage = null;
        let selectedMainImageSource = null; // 'captured' or 'file'

        function selectMainImage(index, source) {
            selectedMainImage = index;
            selectedMainImageSource = source;
            
            // Update visual feedback
            if (source === 'captured') {
                const images = capturedImagesGrid.querySelectorAll('img');
                images.forEach((img, i) => {
                    if (i === index) {
                        img.style.border = '3px solid #0d6efd';
                        img.style.boxShadow = '0 0 10px rgba(13, 110, 253, 0.5)';
                    } else {
                        img.style.border = '2px solid #28a745';
                        img.style.boxShadow = 'none';
                    }
                });
                // Clear file selection
                if (personImagesInput.files.length > 0) {
                    const filePreview = document.getElementById('personFilePreview');
                    filePreview.innerHTML = personImagesInput.files.length + ' ta fayl tanlandi';
                }
            } else if (source === 'file') {
                // For file uploads, we'll handle this differently
                const files = personImagesInput.files;
                if (files && files[index]) {
                    const filePreview = document.getElementById('personFilePreview');
                    filePreview.innerHTML = `<strong>${files[index].name}</strong> - Asosiy rasm sifatida tanlandi`;
                    // Clear captured selection
                    const images = capturedImagesGrid.querySelectorAll('img');
                    images.forEach(img => {
                        img.style.border = '2px solid #28a745';
                        img.style.boxShadow = 'none';
                    });
                }
            }
        }

        // Remove captured image
        window.removeCapturedImage = function(index) {
            capturedImages.splice(index, 1);
            updateCapturedImagesPreview();
            if (capturedImages.length === 0) {
                capturedImagesContainer.style.display = 'none';
                capturedCount.textContent = '0 ta rasm';
            } else {
                capturedCount.textContent = capturedImages.length + ' ta rasm (kameradan)';
            }
        };

        // File input change for person
        personImagesInput.addEventListener('change', (e) => {
            const files = e.target.files;
            if (files.length > 0) {
                let previewHtml = files.length + ' ta fayl tanlandi<br>';
                previewHtml += '<small class="text-muted">Rasmni bosish orqali asosiy rasmini tanlang:</small><br>';
                previewHtml += '<div class="d-flex flex-wrap gap-2 mt-1">';
                
                for (let i = 0; i < files.length; i++) {
                    const file = files[i];
                    if (file.type.startsWith('image/')) {
                        const url = URL.createObjectURL(file);
                        previewHtml += `
                            <div class="position-relative" style="cursor: pointer;" onclick="selectMainImage(${i}, 'file')">
                                <img src="${url}" class="rounded" style="width: 80px; height: 60px; object-fit: cover; border: 2px solid #6c757d;">
                                <span class="position-absolute top-0 start-0 badge bg-secondary" style="font-size: 10px; padding: 2px 4px;">${i + 1}</span>
                            </div>
                        `;
                    }
                }
                previewHtml += '</div>';
                personFilePreview.innerHTML = previewHtml;
                
                // Reset main image selection when files change
                selectedMainImage = null;
                selectedMainImageSource = null;
                
                // Clear captured selection visual feedback
                const images = capturedImagesGrid.querySelectorAll('img');
                images.forEach(img => {
                    img.style.border = '2px solid #28a745';
                    img.style.boxShadow = 'none';
                });
            }
        });

        // Convert data URL to File object
        function dataURLtoFile(dataurl, filename) {
            const arr = dataurl.split(',');
            const mime = arr[0].match(/:(.*?);/)[1];
            const bstr = atob(arr[1]);
            let n = bstr.length;
            const u8arr = new Uint8Array(n);
            while (n--) {
                u8arr[n] = bstr.charCodeAt(n);
            }
            return new File([u8arr], filename, { type: mime });
        }

        // Updated face recognition form submission
        document.getElementById('recognitionForm').addEventListener('submit', async (e) => {
            e.preventDefault();

            const formData = new FormData();
            const threshold = document.getElementById('threshold').value;
            formData.append('threshold', threshold);

            // Check if we have a captured image or file input
            if (recognitionCapturedImage) {
                // Convert data URL to file
                const imageFile = dataURLtoFile(recognitionCapturedImage, 'captured.jpg');
                formData.append('image', imageFile);
            } else if (recognitionImageInput.files[0]) {
                formData.append('image', recognitionImageInput.files[0]);
            } else {
                alert('Iltimos, rasm tanlang yoki kameradan oling');
                return;
            }

            try {
                const response = await fetch('/faces/recognize', {
                    method: 'POST',
                    headers: {
                        'Authorization': 'Bearer ' + authToken,
                    },
                    body: formData,
                });
                
                if (handleAuthError(response)) return;

                const resultDiv = document.getElementById('recognitionResult');
                const resultContent = document.getElementById('resultContent');

                if (response.ok) {
                    const result = await response.json();
                    if (result.recognized) {
                        let imageHtml = '';
                        if (result.primary_image_base64) {
                            imageHtml = `
                                <div class="mt-3">
                                    <p><strong>Asosiy rasm:</strong></p>
                                    <img src="data:image/jpeg;base64,${result.primary_image_base64}" 
                                         class="img-fluid rounded" 
                                         style="max-width: 200px; max-height: 200px; object-fit: cover;">
                                </div>
                            `;
                        }
                        resultContent.innerHTML = `
                            <p><strong class="text-success">Shaxs aniqlandi!</strong></p>
                            <p><strong>F.I.O.:</strong> ${result.full_name}</p>
                            <p><strong>O'xshashlik:</strong> ${(result.similarity * 100).toFixed(2)}%</p>
                            <p><strong>ID:</strong> ${result.person_id}</p>
                            ${imageHtml}
                        `;
                    } else {
                        resultContent.innerHTML = `
                            <p><strong class="text-warning">Shaxs aniqlanmadi</strong></p>
                            <p>${result.message}</p>
                        `;
                    }
                    resultDiv.style.display = 'block';
                } else {
                    const error = await response.json();
                    resultContent.innerHTML = '<p><strong>Xatolik:</strong> ' + (error.detail || 'Nomalum xatolik') + '</p>';
                    resultDiv.style.display = 'block';
                }
            } catch (error) {
                const resultContent = document.getElementById('resultContent');
                resultContent.innerHTML = '<p><strong>Tarmoq xatoligi:</strong> ' + error.message + '</p>';
                document.getElementById('recognitionResult').style.display = 'block';
            }
        });

        // Threshold slider
        document.getElementById('threshold').addEventListener('input', (e) => {
            document.getElementById('thresholdValue').textContent = e.target.value;
        });

        // Check for existing token
        const savedToken = localStorage.getItem('access_token');
        if (savedToken) {
            authToken = savedToken;
            // Also update localStorage to ensure consistency
            localStorage.setItem('access_token', authToken);
            document.getElementById('loginSection').style.display = 'none';
            document.getElementById('mainSection').style.display = 'block';
            loadDepartments();
            loadPersons();
            loadStats();
        }
    </script>
</body>
</html>
    """


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "message": "Face Recognition System is running"
    }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler"""
    logger.error(f"Global exception: {exc}")
    from fastapi.responses import JSONResponse
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message": str(exc) if os.getenv("DEBUG") else "Something went wrong"
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
