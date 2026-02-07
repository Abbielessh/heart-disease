/**
 * Mock data for initial application state
 */

export const mockPatientData = {
  name: "John Doe",
  age: 45,
  gender: "Male",
  email: "john.doe@example.com",
  lastPrediction: {
    result: "No",
    date: "2024-01-15",
    riskLevel: "low",
  },
  assessmentHistory: [
    {
      id: "1",
      date: "2024-01-15",
      result: "No",
      riskLevel: "low",
      chestPain: "Typical Angina",
      restingBP: 120,
      cholesterol: 180,
    },
    {
      id: "2",
      date: "2024-01-10",
      result: "No",
      riskLevel: "low",
      chestPain: "Non-Anginal Pain",
      restingBP: 118,
      cholesterol: 175,
    },
    {
      id: "3",
      date: "2024-01-05",
      result: "Yes",
      riskLevel: "high",
      chestPain: "Atypical Angina",
      restingBP: 145,
      cholesterol: 240,
    },
  ],
  consultations: [
    {
      id: "1",
      date: "2024-01-16",
      status: "assigned",
      doctor: "Dr. Sarah Johnson",
      message: "Need consultation regarding recent assessment results",
    },
    {
      id: "2",
      date: "2024-01-08",
      status: "completed",
      doctor: "Dr. Michael Chen",
      message: "Follow-up on medication",
    },
  ],
};

export const mockDoctorData = {
  name: "Dr. Sarah Johnson",
  email: "sarah.johnson@hospital.com",
  specialization: "Cardiology",
  assignedPatients: [
    {
      id: "1",
      name: "John Doe",
      age: 45,
      gender: "Male",
      lastResult: "No",
      lastAssessment: "2024-01-15",
      riskLevel: "low",
    },
    {
      id: "2",
      name: "Jane Smith",
      age: 52,
      gender: "Female",
      lastResult: "Yes",
      lastAssessment: "2024-01-14",
      riskLevel: "high",
    },
    {
      id: "3",
      name: "Robert Brown",
      age: 38,
      gender: "Male",
      lastResult: "No",
      lastAssessment: "2024-01-13",
      riskLevel: "low",
    },
  ],
  pendingConsultations: 3,
  unreadMessages: 5,
};

export const mockAdminData = {
  username: "admin",
  stats: {
    totalPatients: 156,
    totalDoctors: 12,
    activeConsultations: 23,
    totalAssignments: 134,
  },
  patientsRequestingConsultation: [
    {
      id: "1",
      name: "Alice Williams",
      age: 48,
      requestDate: "2024-01-16",
      message: "Experiencing chest pain, need urgent consultation",
    },
    {
      id: "2",
      name: "David Martinez",
      age: 55,
      requestDate: "2024-01-16",
      message: "Follow-up on recent test results",
    },
  ],
  doctors: [
    {
      id: "1",
      name: "Dr. Sarah Johnson",
      specialization: "Cardiology",
      assignedPatients: 15,
    },
    {
      id: "2",
      name: "Dr. Michael Chen",
      specialization: "Internal Medicine",
      assignedPatients: 12,
    },
    {
      id: "3",
      name: "Dr. Emily Davis",
      specialization: "Cardiology",
      assignedPatients: 18,
    },
  ],
};

export const mockChatMessages = [
  {
    id: "1",
    sender: "doctor",
    senderName: "Dr. Sarah Johnson",
    message: "Hello! I reviewed your recent assessment. How are you feeling today?",
    timestamp: "2024-01-16T10:30:00",
  },
  {
    id: "2",
    sender: "patient",
    senderName: "John Doe",
    message: "Hi Doctor, I am feeling much better. The medication is helping.",
    timestamp: "2024-01-16T10:35:00",
  },
  {
    id: "3",
    sender: "doctor",
    senderName: "Dr. Sarah Johnson",
    message:
      "That is great to hear! Continue with the current medication and let me know if you experience any side effects.",
    timestamp: "2024-01-16T10:40:00",
  },
  {
    id: "4",
    sender: "patient",
    senderName: "John Doe",
    message: "Will do. Thank you, Doctor!",
    timestamp: "2024-01-16T10:42:00",
  },
];
