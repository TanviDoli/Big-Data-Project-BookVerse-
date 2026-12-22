import React, { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { AlertCircle, ArrowRight, Eye, EyeOff, Lock, Mail, User as UserIcon } from "lucide-react";
import { Navbar } from "../components/Navbar";
import { apiFetch, ApiError } from "../lib/api";
import { useAuth } from "../context/AuthContext";
import type { User } from "../types";

export function LoginPage() {
  const navigate = useNavigate();
  const { setUser } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPw, setShowPw] = useState(false);
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const onSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setSubmitting(true);
    try {
      const res = await apiFetch<{ user: User }>("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({ email, password }),
      });
      setUser(res.user);
      navigate(res.user.onboarding_completed ? "/home" : "/onboarding", { replace: true });
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not sign in. Please try again.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen bg-bv-bg text-bv-text">
      <Navbar />
      <main className="relative mx-auto flex max-w-md flex-col justify-center px-4 py-16">
        <div className="glass-panel rounded-3xl p-8 shadow-card">
          <h1 className="font-display text-2xl font-extrabold">Welcome back</h1>
          <p className="mt-1.5 text-sm text-bv-muted">Log in to view your personalized new-book matches.</p>

          {error && (
            <div className="mt-5 flex items-start gap-2.5 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-sm text-rose-400">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <form onSubmit={onSubmit} className="mt-6 space-y-4">
            <div>
              <label className="mb-1.5 block text-xs font-semibold text-bv-muted">Email</label>
              <div className="relative">
                <Mail className="absolute left-3.5 top-3 h-4 w-4 text-bv-muted" />
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="reader@example.com"
                  className="w-full rounded-xl border border-bv-border bg-bv-elevated py-2.5 pl-10 pr-4 text-sm text-bv-text outline-none focus:border-bv-primary"
                />
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-semibold text-bv-muted">Password</label>
              <div className="relative">
                <Lock className="absolute left-3.5 top-3 h-4 w-4 text-bv-muted" />
                <input
                  type={showPw ? "text" : "password"}
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Your password"
                  className="w-full rounded-xl border border-bv-border bg-bv-elevated py-2.5 pl-10 pr-10 text-sm text-bv-text outline-none focus:border-bv-primary"
                />
                <button
                  type="button"
                  onClick={() => setShowPw((v) => !v)}
                  aria-label="Toggle password visibility"
                  className="absolute right-3 top-2.5 text-bv-muted hover:text-bv-text"
                >
                  {showPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="mt-2 flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-bv-primary to-bv-accent py-3 text-sm font-bold text-white shadow-glow transition hover:opacity-95 disabled:opacity-60"
            >
              {submitting ? "Signing in..." : "Log in"}
              <ArrowRight className="h-4 w-4" />
            </button>
          </form>

          <p className="mt-6 text-center text-sm text-bv-muted">
            New to BookVerse?{" "}
            <Link to="/signup" className="font-semibold text-bv-accent hover:underline">
              Create an account
            </Link>
          </p>
        </div>
      </main>
    </div>
  );
}

export function SignupPage() {
  const navigate = useNavigate();
  const { setUser } = useAuth();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const onSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    if (password.length < 8) {
      setError("Password must be at least 8 characters long.");
      return;
    }
    if (password !== confirmPassword) {
      setError("Passwords do not match.");
      return;
    }
    setSubmitting(true);
    try {
      const res = await apiFetch<{ user: User }>("/api/auth/signup", {
        method: "POST",
        body: JSON.stringify({ name, email, password, confirm_password: confirmPassword }),
      });
      setUser(res.user);
      navigate("/onboarding", { replace: true });
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not create account.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen bg-bv-bg text-bv-text">
      <Navbar />
      <main className="relative mx-auto flex max-w-md flex-col justify-center px-4 py-14">
        <div className="glass-panel rounded-3xl p-8 shadow-card">
          <h1 className="font-display text-2xl font-extrabold">Create your account</h1>
          <p className="mt-1.5 text-sm text-bv-muted">Tell us what you love and unlock personalized new-book picks.</p>

          {error && (
            <div className="mt-5 flex items-start gap-2.5 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-sm text-rose-400">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <form onSubmit={onSubmit} className="mt-6 space-y-4">
            <div>
              <label className="mb-1.5 block text-xs font-semibold text-bv-muted">Full Name</label>
              <div className="relative">
                <UserIcon className="absolute left-3.5 top-3 h-4 w-4 text-bv-muted" />
                <input
                  type="text"
                  required
                  minLength={2}
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="Aarav Sharma"
                  className="w-full rounded-xl border border-bv-border bg-bv-elevated py-2.5 pl-10 pr-4 text-sm text-bv-text outline-none focus:border-bv-primary"
                />
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-semibold text-bv-muted">Email</label>
              <div className="relative">
                <Mail className="absolute left-3.5 top-3 h-4 w-4 text-bv-muted" />
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="reader@example.com"
                  className="w-full rounded-xl border border-bv-border bg-bv-elevated py-2.5 pl-10 pr-4 text-sm text-bv-text outline-none focus:border-bv-primary"
                />
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-semibold text-bv-muted">Password (min 8 chars)</label>
              <div className="relative">
                <Lock className="absolute left-3.5 top-3 h-4 w-4 text-bv-muted" />
                <input
                  type="password"
                  required
                  minLength={8}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Create a strong password"
                  className="w-full rounded-xl border border-bv-border bg-bv-elevated py-2.5 pl-10 pr-4 text-sm text-bv-text outline-none focus:border-bv-primary"
                />
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-semibold text-bv-muted">Confirm Password</label>
              <div className="relative">
                <Lock className="absolute left-3.5 top-3 h-4 w-4 text-bv-muted" />
                <input
                  type="password"
                  required
                  minLength={8}
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="Repeat your password"
                  className="w-full rounded-xl border border-bv-border bg-bv-elevated py-2.5 pl-10 pr-4 text-sm text-bv-text outline-none focus:border-bv-primary"
                />
              </div>
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="mt-2 flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-bv-primary to-bv-accent py-3 text-sm font-bold text-white shadow-glow transition hover:opacity-95 disabled:opacity-60"
            >
              {submitting ? "Creating account..." : "Sign up & personalize"}
              <ArrowRight className="h-4 w-4" />
            </button>
          </form>

          <p className="mt-6 text-center text-sm text-bv-muted">
            Already have an account?{" "}
            <Link to="/login" className="font-semibold text-bv-accent hover:underline">
              Log in
            </Link>
          </p>
        </div>
      </main>
    </div>
  );
}
