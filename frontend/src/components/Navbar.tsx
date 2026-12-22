import React, { useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { BookMarked, Compass, LogOut, Menu, Moon, Shield, Sun, User as UserIcon, X } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useTheme } from "../context/ThemeContext";

export function BrandLogo() {
  return (
    <span className="inline-flex items-center gap-2 font-display text-lg font-extrabold tracking-tight text-bv-text">
      <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-gradient-to-br from-bv-primary to-bv-accent text-white shadow-glow">
        <svg viewBox="0 0 24 24" className="h-4.5 w-4.5" fill="none" stroke="currentColor" strokeWidth="2.2">
          <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" strokeLinecap="round" strokeLinejoin="round" />
          <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </span>
      Book<span className="text-bv-accent">Verse</span>
    </span>
  );
}

export function Navbar() {
  const { user, logout } = useAuth();
  const { theme, toggleTheme } = useTheme();
  const location = useLocation();
  const navigate = useNavigate();
  const [mobileOpen, setMobileOpen] = useState(false);

  const navItems = [
    { to: "/home", label: "Home", icon: Compass },
    { to: "/library", label: "My Library", icon: BookMarked },
    { to: "/profile", label: "Profile", icon: UserIcon },
  ];
  if (user?.role === "admin") {
    navItems.push({ to: "/admin", label: "Admin", icon: Shield });
  }

  const handleLogout = async () => {
    await logout();
    navigate("/");
  };

  return (
    <header className="sticky top-0 z-40 border-b border-bv-border bg-bv-bg/80 backdrop-blur-xl">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
        <Link to={user ? "/home" : "/"} className="shrink-0">
          <BrandLogo />
        </Link>

        {/* Desktop nav */}
        {user ? (
          <nav className="hidden items-center gap-1 md:flex">
            {navItems.map(({ to, label, icon: Icon }) => {
              const active = location.pathname.startsWith(to);
              return (
                <Link
                  key={to}
                  to={to}
                  className={`inline-flex items-center gap-2 rounded-xl px-3.5 py-2 text-sm font-medium transition ${
                    active
                      ? "bg-bv-primary/15 text-bv-accent"
                      : "text-bv-muted hover:bg-bv-elevated hover:text-bv-text"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  {label}
                </Link>
              );
            })}
          </nav>
        ) : null}

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={toggleTheme}
            aria-label="Toggle theme"
            className="flex h-9 w-9 items-center justify-center rounded-xl border border-bv-border bg-bv-surface text-bv-muted transition hover:text-bv-text"
          >
            {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>

          {user ? (
            <>
              <button
                type="button"
                onClick={handleLogout}
                className="hidden items-center gap-1.5 rounded-xl border border-bv-border bg-bv-surface px-3.5 py-2 text-sm font-medium text-bv-muted transition hover:text-bv-text md:inline-flex"
              >
                <LogOut className="h-4 w-4" />
                Log out
              </button>
              <button
                type="button"
                onClick={() => setMobileOpen((v) => !v)}
                aria-label="Menu"
                className="flex h-9 w-9 items-center justify-center rounded-xl border border-bv-border bg-bv-surface text-bv-text md:hidden"
              >
                {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
              </button>
            </>
          ) : (
            <div className="flex items-center gap-2">
              <Link
                to="/login"
                className="rounded-xl px-3.5 py-2 text-sm font-semibold text-bv-text transition hover:bg-bv-elevated"
              >
                Log in
              </Link>
              <Link
                to="/signup"
                className="rounded-xl bg-bv-primary px-4 py-2 text-sm font-semibold text-white shadow-glow transition hover:bg-bv-accent"
              >
                Sign up
              </Link>
            </div>
          )}
        </div>
      </div>

      {/* Mobile menu */}
      {user && mobileOpen && (
        <div className="border-t border-bv-border bg-bv-surface px-4 py-3 md:hidden">
          <div className="flex flex-col gap-1">
            {navItems.map(({ to, label, icon: Icon }) => {
              const active = location.pathname.startsWith(to);
              return (
                <Link
                  key={to}
                  to={to}
                  onClick={() => setMobileOpen(false)}
                  className={`flex items-center gap-2.5 rounded-xl px-3.5 py-2.5 text-sm font-medium ${
                    active ? "bg-bv-primary/15 text-bv-accent" : "text-bv-muted hover:bg-bv-elevated"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  {label}
                </Link>
              );
            })}
            <button
              type="button"
              onClick={handleLogout}
              className="mt-1 flex items-center gap-2.5 rounded-xl px-3.5 py-2.5 text-left text-sm font-medium text-rose-400 hover:bg-rose-500/10"
            >
              <LogOut className="h-4 w-4" />
              Log out
            </button>
          </div>
        </div>
      )}
    </header>
  );
}
