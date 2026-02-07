/**
 * API Client for Flask backend integration
 * Handles all HTTP requests with proper error handling
 */

interface ApiResponse<T = any> {
  success: boolean;
  data?: T;
  error?: string;
  message?: string;
}

class ApiClient {
  private baseUrl: string;

  constructor(baseUrl: string = "") {
    this.baseUrl = baseUrl;
  }

  private async request<T>(endpoint: string, options: RequestInit = {}): Promise<ApiResponse<T>> {
    try {
      const response = await fetch(`${this.baseUrl}${endpoint}`, {
        ...options,
        headers: {
          "Content-Type": "application/json",
          ...options.headers,
        },
        credentials: "include", // Include cookies for session management
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const data = await response.json();
      return { success: true, data };
    } catch (error) {
      return {
        success: false,
        error: error instanceof Error ? error.message : "An error occurred",
      };
    }
  }

  // Auth endpoints
  async login(email: string, password: string) {
    return this.request("/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    });
  }

  async signup(userData: { name: string; age: number; gender: string; email: string; password: string }) {
    return this.request("/signup", {
      method: "POST",
      body: JSON.stringify(userData),
    });
  }

  async doctorLogin(email: string, password: string) {
    return this.request("/doctor_login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    });
  }

  async adminLogin(username: string, password: string) {
    return this.request("/admin_login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    });
  }

  async logout() {
    return this.request("/logout");
  }

  // Patient endpoints
  async getDashboard() {
    return this.request("/dashboard");
  }

  async submitHeartDiseasePrediction(data: any) {
    return this.request("/heart_disease", {
      method: "POST",
      body: JSON.stringify(data),
    });
  }

  async getReport() {
    return this.request("/report");
  }

  async downloadReport() {
    return this.request("/download_report");
  }

  async generatePdf() {
    return this.request("/generate_pdf");
  }

  async submitConsultRequest(message: string) {
    return this.request("/consult_request", {
      method: "POST",
      body: JSON.stringify({ message }),
    });
  }

  async getPatientChat() {
    return this.request("/patient_chat");
  }

  async sendPatientMessage(message: string) {
    return this.request("/patient_chat", {
      method: "POST",
      body: JSON.stringify({ message }),
    });
  }

  async updateAccount(data: any) {
    return this.request("/edit_account", {
      method: "POST",
      body: JSON.stringify(data),
    });
  }

  // Doctor endpoints
  async getDoctorDashboard() {
    return this.request("/doctor_dashboard");
  }

  async getDoctorChat(patientId: string) {
    return this.request(`/doctor_chat/${patientId}`);
  }

  async sendDoctorMessage(patientId: string, message: string) {
    return this.request(`/doctor_chat/${patientId}`, {
      method: "POST",
      body: JSON.stringify({ message }),
    });
  }

  async getPatientConsultation(patientId: string) {
    return this.request(`/patient_consultation/${patientId}`);
  }

  // Admin endpoints
  async getAdminDashboard() {
    return this.request("/admin_dashboard");
  }

  async assignPatient(patientId: string, doctorId: string) {
    return this.request("/assign_patient", {
      method: "POST",
      body: JSON.stringify({ patient_id: patientId, doctor_id: doctorId }),
    });
  }
}

export const apiClient = new ApiClient();
