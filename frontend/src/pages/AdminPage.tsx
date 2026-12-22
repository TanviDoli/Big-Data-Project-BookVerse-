import React, { useCallback, useEffect, useState } from "react";
import { CheckCircle2, Plus, RefreshCw, Search, Shield, Trash2 } from "lucide-react";
import { Navbar } from "../components/Navbar";
import { apiFetch, ApiError } from "../lib/api";
import type { Book } from "../types";

export function AdminPage() {
  const [tab, setTab] = useState<"overview" | "books" | "jobs" | "users" | "audit">("overview");
  const [stats, setStats] = useState<any>(null);
  const [books, setBooks] = useState<Book[]>([]);
  const [jobs, setJobs] = useState<any[]>([]);
  const [users, setUsers] = useState<any[]>([]);
  const [logs, setLogs] = useState<any[]>([]);
  const [q, setQ] = useState("");
  const [toast, setToast] = useState("");
  const [error, setError] = useState("");
  const [showAdd, setShowAdd] = useState(false);

  const [newBook, setNewBook] = useState({
    title: "",
    authors: "",
    genres: "",
    description: "",
    cover_url: "",
    isbn: "",
    publication_year: "",
    language_code: "eng",
    publisher: "",
  });

  const notify = (m: string) => {
    setToast(m);
    setTimeout(() => setToast(""), 3500);
  };

  const loadAll = useCallback(async () => {
    setError("");
    try {
      const [s, b, j, u, l] = await Promise.all([
        apiFetch("/api/admin/stats"),
        apiFetch<{ items: Book[] }>(`/api/admin/books?page_size=30&q=${encodeURIComponent(q)}`),
        apiFetch<{ items: any[] }>("/api/admin/jobs"),
        apiFetch<{ items: any[] }>("/api/admin/users"),
        apiFetch<{ items: any[] }>("/api/admin/audit-logs"),
      ]);
      setStats(s);
      setBooks(b.items || []);
      setJobs(j.items || []);
      setUsers(u.items || []);
      setLogs(l.items || []);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not load admin dashboard.");
    }
  }, [q]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleAddBook = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const payload = {
        title: newBook.title.trim(),
        authors: newBook.authors.split(",").map((s) => s.trim()).filter(Boolean),
        genres: newBook.genres.split(",").map((s) => s.trim()).filter(Boolean),
        description: newBook.description.trim(),
        cover_url: newBook.cover_url.trim(),
        isbn: newBook.isbn.trim(),
        publication_year: newBook.publication_year ? Number(newBook.publication_year) : null,
        language_code: newBook.language_code.trim() || "eng",
        publisher: newBook.publisher.trim(),
      };
      await apiFetch("/api/admin/books", { method: "POST", body: JSON.stringify(payload) });
      setShowAdd(false);
      setNewBook({
        title: "", authors: "", genres: "", description: "",
        cover_url: "", isbn: "", publication_year: "", language_code: "eng", publisher: "",
      });
      notify("Book added! NLP-to-ALS factor mapping job started.");
      loadAll();
      setTimeout(loadAll, 2500);
    } catch (err: any) {
      notify(err?.message || "Failed to add book.");
    }
  };

  const handleDisable = async (bookId: string) => {
    await apiFetch(`/api/admin/books/${encodeURIComponent(bookId)}`, { method: "DELETE" });
    notify("Book disabled (soft-delete policy).");
    loadAll();
  };

  const handleRetryJob = async (jobId: string) => {
    await apiFetch(`/api/admin/jobs/${encodeURIComponent(jobId)}/retry`, { method: "POST" });
    notify("Ingestion job retried.");
    loadAll();
  };

  return (
    <div className="min-h-screen bg-bv-bg text-bv-text">
      <Navbar />
      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        {toast && (
          <div className="fixed bottom-6 right-6 z-50 flex items-center gap-2 rounded-2xl border border-bv-primary/40 bg-bv-surface px-4 py-3 text-sm font-medium shadow-card">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            {toast}
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <Shield className="h-6 w-6 text-bv-accent" />
            <div>
              <h1 className="font-display text-3xl font-extrabold">Admin Console</h1>
              <p className="text-xs text-bv-muted">Live catalogue management, ingestion jobs, and platform health.</p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setShowAdd(true)}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-bv-primary to-bv-accent px-5 py-2.5 text-sm font-bold text-white shadow-glow"
          >
            <Plus className="h-4 w-4" />
            Add new book
          </button>
        </div>

        {error && (
          <div className="mt-6 rounded-2xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-400">
            {error}
          </div>
        )}

        {/* Tabs */}
        <div className="mt-6 flex flex-wrap gap-2">
          {(["overview", "books", "jobs", "users", "audit"] as const).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setTab(t)}
              className={`rounded-xl border px-4 py-2 text-sm font-semibold capitalize transition ${
                tab === t
                  ? "border-bv-primary bg-bv-primary text-white shadow-glow"
                  : "border-bv-border bg-bv-surface text-bv-muted hover:text-bv-text"
              }`}
            >
              {t}
            </button>
          ))}
        </div>

        {tab === "overview" && stats && (
          <div className="mt-6 space-y-6">
            <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
              {[
                ["Registered Users", stats.users_total],
                ["Total Books", stats.books_total],
                ["New-to-Model Books", stats.books_new],
                ["Existing Warm Books", stats.books_existing],
                ["Website Ratings", stats.ratings_website_total],
                ["Stored Factors", stats.factors_total],
                ["Jobs Ready", stats.ingestion_jobs?.ready ?? 0],
                ["Jobs Failed", stats.ingestion_jobs?.failed ?? 0],
              ].map(([label, val]) => (
                <div key={label as string} className="glass-panel rounded-2xl p-5">
                  <p className="text-xs text-bv-muted">{label}</p>
                  <p className="mt-1 font-display text-2xl font-extrabold">{Number(val).toLocaleString()}</p>
                </div>
              ))}
            </div>

            <div className="glass-panel rounded-3xl p-6">
              <h2 className="font-display text-lg font-bold">System Health &amp; Active Model</h2>
              <div className="mt-3 grid gap-3 text-sm sm:grid-cols-3">
                <div className="rounded-xl border border-bv-border bg-bv-elevated p-3.5">
                  <p className="text-xs text-bv-muted">MongoDB Feature Store</p>
                  <p className={`mt-1 font-bold ${stats.system_health?.mongodb ? "text-emerald-400" : "text-rose-400"}`}>
                    {stats.system_health?.mongodb ? "Connected" : "Unavailable"}
                  </p>
                </div>
                <div className="rounded-xl border border-bv-border bg-bv-elevated p-3.5">
                  <p className="text-xs text-bv-muted">ML Serving Bundle</p>
                  <p className={`mt-1 font-bold ${stats.system_health?.ml_bundle_ready ? "text-emerald-400" : "text-rose-400"}`}>
                    {stats.system_health?.ml_bundle_ready ? "Ready (no retrain)" : "Not ready"}
                  </p>
                </div>
                <div className="rounded-xl border border-bv-border bg-bv-elevated p-3.5">
                  <p className="text-xs text-bv-muted">Active Model Version</p>
                  <p className="mt-1 truncate font-mono text-xs font-semibold">
                    {stats.active_model?.model_version || "None"}
                  </p>
                </div>
              </div>
            </div>
          </div>
        )}

        {tab === "books" && (
          <div className="mt-6 space-y-4">
            <div className="relative max-w-md">
              <Search className="absolute left-3.5 top-2.5 h-4 w-4 text-bv-muted" />
              <input
                type="text"
                value={q}
                onChange={(e) => setQ(e.target.value)}
                placeholder="Search catalogue..."
                className="w-full rounded-xl border border-bv-border bg-bv-surface py-2 pl-10 pr-4 text-sm outline-none focus:border-bv-primary"
              />
            </div>
            <div className="glass-panel overflow-x-auto rounded-2xl">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-bv-border text-bv-muted">
                  <tr>
                    <th className="p-3.5">Title</th>
                    <th className="p-3.5">Authors</th>
                    <th className="p-3.5">Catalogue</th>
                    <th className="p-3.5">Status</th>
                    <th className="p-3.5 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-bv-border">
                  {books.map((b) => (
                    <tr key={b.book_id}>
                      <td className="max-w-xs truncate p-3.5 font-semibold">{b.title}</td>
                      <td className="max-w-[180px] truncate p-3.5 text-bv-muted">{b.authors?.join(", ")}</td>
                      <td className="p-3.5 capitalize">{b.catalogue_type}</td>
                      <td className="p-3.5">
                        <span className="rounded-full bg-bv-elevated px-2.5 py-0.5 capitalize">{b.is_active === false ? "disabled" : b.status}</span>
                      </td>
                      <td className="p-3.5 text-right">
                        {b.is_active !== false && (
                          <button
                            type="button"
                            onClick={() => handleDisable(b.book_id)}
                            className="rounded-lg p-1.5 text-bv-muted hover:bg-rose-500/10 hover:text-rose-400"
                            title="Disable book"
                          >
                            <Trash2 className="h-4 w-4" />
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {tab === "jobs" && (
          <div className="glass-panel mt-6 overflow-x-auto rounded-2xl">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-bv-border text-bv-muted">
                <tr>
                  <th className="p-3.5">Job ID</th>
                  <th className="p-3.5">Book ID</th>
                  <th className="p-3.5">Reason</th>
                  <th className="p-3.5">Status</th>
                  <th className="p-3.5">Error</th>
                  <th className="p-3.5 text-right">Retry</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-bv-border">
                {jobs.length === 0 ? (
                  <tr>
                    <td colSpan={6} className="p-6 text-center text-bv-muted">No ingestion jobs yet.</td>
                  </tr>
                ) : (
                  jobs.map((j) => (
                    <tr key={j.job_id}>
                      <td className="p-3.5 font-mono">{j.job_id}</td>
                      <td className="p-3.5 font-mono">{j.book_id}</td>
                      <td className="p-3.5">{j.reason}</td>
                      <td className="p-3.5 capitalize">{j.status}</td>
                      <td className="max-w-xs truncate p-3.5 text-rose-400">{j.error || "—"}</td>
                      <td className="p-3.5 text-right">
                        {j.status === "failed" && (
                          <button
                            type="button"
                            onClick={() => handleRetryJob(j.job_id)}
                            className="inline-flex items-center gap-1 rounded-lg bg-bv-elevated px-2.5 py-1 hover:text-bv-accent"
                          >
                            <RefreshCw className="h-3.5 w-3.5" /> Retry
                          </button>
                        )}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        )}

        {tab === "users" && (
          <div className="glass-panel mt-6 overflow-x-auto rounded-2xl">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-bv-border text-bv-muted">
                <tr>
                  <th className="p-3.5">Name</th>
                  <th className="p-3.5">Email</th>
                  <th className="p-3.5">Role</th>
                  <th className="p-3.5">Onboarding</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-bv-border">
                {users.map((u) => (
                  <tr key={u.user_id}>
                    <td className="p-3.5 font-semibold">{u.name}</td>
                    <td className="p-3.5 text-bv-muted">{u.email}</td>
                    <td className="p-3.5 capitalize">{u.role}</td>
                    <td className="p-3.5">{u.onboarding_completed ? "Complete" : "Pending"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {tab === "audit" && (
          <div className="glass-panel mt-6 overflow-x-auto rounded-2xl">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-bv-border text-bv-muted">
                <tr>
                  <th className="p-3.5">Action</th>
                  <th className="p-3.5">Actor</th>
                  <th className="p-3.5">Details</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-bv-border">
                {logs.map((l, idx) => (
                  <tr key={idx}>
                    <td className="p-3.5 font-mono font-semibold">{l.action}</td>
                    <td className="p-3.5 text-bv-muted">{l.actor_email}</td>
                    <td className="p-3.5">{l.details}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* Add Book Modal */}
        {showAdd && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm">
            <form
              onSubmit={handleAddBook}
              className="glass-panel max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-3xl p-6 shadow-card"
            >
              <h2 className="font-display text-xl font-extrabold">Add a new book</h2>
              <p className="mt-1 text-xs text-bv-muted">
                Automatically generates NLP embedding &amp; ALS-compatible factor without retraining ALS.
              </p>
              <div className="mt-4 space-y-3">
                <input required placeholder="Title *" value={newBook.title} onChange={(e) => setNewBook({ ...newBook, title: e.target.value })} className="w-full rounded-xl border border-bv-border bg-bv-elevated px-3.5 py-2 text-sm outline-none" />
                <input required placeholder="Authors (comma separated) *" value={newBook.authors} onChange={(e) => setNewBook({ ...newBook, authors: e.target.value })} className="w-full rounded-xl border border-bv-border bg-bv-elevated px-3.5 py-2 text-sm outline-none" />
                <input required placeholder="Genres (comma separated) *" value={newBook.genres} onChange={(e) => setNewBook({ ...newBook, genres: e.target.value })} className="w-full rounded-xl border border-bv-border bg-bv-elevated px-3.5 py-2 text-sm outline-none" />
                <textarea rows={3} placeholder="Description" value={newBook.description} onChange={(e) => setNewBook({ ...newBook, description: e.target.value })} className="w-full rounded-xl border border-bv-border bg-bv-elevated px-3.5 py-2 text-sm outline-none" />
                <input placeholder="Cover URL (https://...)" value={newBook.cover_url} onChange={(e) => setNewBook({ ...newBook, cover_url: e.target.value })} className="w-full rounded-xl border border-bv-border bg-bv-elevated px-3.5 py-2 text-sm outline-none" />
                <div className="grid grid-cols-2 gap-3">
                  <input placeholder="Year" type="number" value={newBook.publication_year} onChange={(e) => setNewBook({ ...newBook, publication_year: e.target.value })} className="rounded-xl border border-bv-border bg-bv-elevated px-3.5 py-2 text-sm outline-none" />
                  <input placeholder="ISBN" value={newBook.isbn} onChange={(e) => setNewBook({ ...newBook, isbn: e.target.value })} className="rounded-xl border border-bv-border bg-bv-elevated px-3.5 py-2 text-sm outline-none" />
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <input placeholder="Language (eng)" value={newBook.language_code} onChange={(e) => setNewBook({ ...newBook, language_code: e.target.value })} className="rounded-xl border border-bv-border bg-bv-elevated px-3.5 py-2 text-sm outline-none" />
                  <input placeholder="Publisher" value={newBook.publisher} onChange={(e) => setNewBook({ ...newBook, publisher: e.target.value })} className="rounded-xl border border-bv-border bg-bv-elevated px-3.5 py-2 text-sm outline-none" />
                </div>
              </div>
              <div className="mt-5 flex justify-end gap-2">
                <button type="button" onClick={() => setShowAdd(false)} className="rounded-xl border border-bv-border px-4 py-2 text-sm">
                  Cancel
                </button>
                <button type="submit" className="rounded-xl bg-bv-primary px-5 py-2 text-sm font-bold text-white shadow-glow">
                  Add &amp; generate factor
                </button>
              </div>
            </form>
          </div>
        )}
      </main>
    </div>
  );
}
