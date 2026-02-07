import { useState } from "react";
import { Link, useNavigate } from "react-router";
import { AuthLayout } from "~/components/auth-layout/auth-layout";
import { Button } from "~/components/ui/button/button";
import { Input } from "~/components/ui/input/input";
import { apiClient } from "~/utils/api-client";
import { useToast } from "~/hooks/use-toast";
import styles from "./login.module.css";

export default function PatientLogin() {
  const navigate = useNavigate();
  const { toast } = useToast();
  const [formData, setFormData] = useState({
    email: "",
    password: "",
  });
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setIsLoading(true);

    const result = await apiClient.login(formData.email, formData.password);

    if (result.success) {
      toast({
        title: "Login successful",
        description: "Welcome back!",
      });
      navigate("/patient/dashboard");
    } else {
      setError(result.error || "Login failed. Please check your credentials.");
    }

    setIsLoading(false);
  };

  return (
    <AuthLayout title="Patient Login" subtitle="Access your health dashboard and reports">
      <form className={styles.form} onSubmit={handleSubmit}>
        {error && <div className={styles.errorMessage}>{error}</div>}

        <div className={styles.formGroup}>
          <label htmlFor="email" className={styles.label}>
            Email Address
          </label>
          <Input
            id="email"
            name="email"
            type="email"
            placeholder="Enter your email"
            value={formData.email}
            onChange={(e) => setFormData({ ...formData, email: e.target.value })}
            required
            className={styles.input}
          />
        </div>

        <div className={styles.formGroup}>
          <label htmlFor="password" className={styles.label}>
            Password
          </label>
          <Input
            id="password"
            name="password"
            type="password"
            placeholder="Enter your password"
            value={formData.password}
            onChange={(e) => setFormData({ ...formData, password: e.target.value })}
            required
            className={styles.input}
          />
        </div>

        <div className={styles.forgotPassword}>
          <a href="#" className={styles.forgotPasswordLink}>
            Forgot password?
          </a>
        </div>

        <Button type="submit" className={styles.submitButton} disabled={isLoading}>
          {isLoading ? "Signing in..." : "Sign In"}
        </Button>

        <div className={styles.divider}>
          <div className={styles.dividerLine} />
          <span>OR</span>
          <div className={styles.dividerLine} />
        </div>

        <p className={styles.signupPrompt}>
          Don't have an account?{" "}
          <Link to="/patient/signup" className={styles.signupLink}>
            Sign up now
          </Link>
        </p>
      </form>
    </AuthLayout>
  );
}
