import type React from "react";
import { Activity } from "lucide-react";
import styles from "./auth-layout.module.css";

interface AuthLayoutProps {
  /**
   * The main content to display in the form area
   * @important
   */
  children: React.ReactNode;
  /**
   * Title displayed above the form
   * @important
   */
  title: string;
  /**
   * Subtitle or description text
   */
  subtitle?: string;
  /**
   * Additional CSS class name
   */
  className?: string;
}

/**
 * Authentication layout wrapper
 * Provides consistent branding and structure for login/signup pages
 */
export function AuthLayout({ children, title, subtitle, className }: AuthLayoutProps) {
  return (
    <div className={styles.container}>
      <div className={styles.leftPanel}>
        <div className={styles.brandLogo}>
          <Activity className={styles.brandIcon} />
          <span className={styles.brandText}>HeartCare</span>
        </div>
        <p className={styles.brandDescription}>
          Advanced AI-Powered Heart Disease Prediction System for comprehensive cardiovascular risk assessment and
          patient care management
        </p>
      </div>

      <div className={styles.rightPanel}>
        <div className={styles.formCard}>
          <div className={styles.formHeader}>
            <h1 className={styles.formTitle}>{title}</h1>
            {subtitle && <p className={styles.formSubtitle}>{subtitle}</p>}
          </div>
          {children}
        </div>
      </div>
    </div>
  );
}
