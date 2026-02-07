import { Link } from "react-router";
import { Activity, User, Stethoscope, Shield } from "lucide-react";
import { Button } from "~/components/ui/button/button";
import styles from "./home.module.css";

/**
 * Landing page with role selector
 * Allows users to choose between Patient, Doctor, and Admin roles
 */
export default function Home() {
  const roles = [
    {
      id: "patient",
      title: "Patient",
      description: "Access your health assessments, view reports, and consult with doctors",
      icon: User,
      link: "/patient/login",
      color: "accent",
    },
    {
      id: "doctor",
      title: "Doctor",
      description: "Manage patients, review assessments, and provide consultations",
      icon: Stethoscope,
      link: "/doctor/login",
      color: "success",
    },
    {
      id: "admin",
      title: "Admin",
      description: "Manage system users, assign patients to doctors, and oversee operations",
      icon: Shield,
      link: "/admin/login",
      color: "warning",
    },
  ];

  return (
    <div className={styles.container}>
      <header className={styles.header}>
        <div className={styles.logo}>
          <Activity className={styles.logoIcon} />
          <span className={styles.logoText}>HeartCare</span>
        </div>
      </header>

      <main className={styles.main}>
        <div className={styles.hero}>
          <h1 className={styles.title}>Heart Disease Prediction System</h1>
          <p className={styles.subtitle}>Advanced AI-Powered Cardiovascular Risk Assessment</p>
          <p className={styles.description}>
            Our comprehensive platform helps patients monitor their heart health, enables doctors to provide expert
            care, and allows administrators to manage the entire healthcare ecosystem efficiently.
          </p>
        </div>

        <div className={styles.roleCards}>
          {roles.map((role) => {
            const Icon = role.icon;
            return (
              <div key={role.id} className={styles.roleCard}>
                <div className={styles.roleIconWrapper}>
                  <Icon className={styles.roleIcon} />
                </div>
                <h2 className={styles.roleTitle}>{role.title}</h2>
                <p className={styles.roleDescription}>{role.description}</p>
                <Link to={role.link}>
                  <Button className={styles.roleButton}>Continue as {role.title}</Button>
                </Link>
              </div>
            );
          })}
        </div>
      </main>
    </div>
  );
}
