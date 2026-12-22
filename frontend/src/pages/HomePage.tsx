import React, { useCallback, useEffect, useState } from "react";
import { Compass, RefreshCw, Search, Sparkles } from "lucide-react";
import { Navbar } from "../components/Navbar";
import { BookCard } from "../components/BookCard";
import { apiFetch } from "../lib/api";
import { useAuth } from "../context/AuthContext";
import type { Book, GenreOption, RecommendationResponse } from "../types";

export function HomePage() {
  const { user } = useAuth();
  const [mode, setMode] = useState<"new" | "existing">("new");
  const [data, setData] = useState<RecommendationResponse | null>(null);
  const [genres, setGenres] = useState<GenreOption[]>([]);
  const [q, setQ] = useState("");
  const [genre, setGenre] = useState("");
  const [sort, setSort] = useState("match");
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [savingId, setSavingId] = useState<string | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    apiFetch<{ genres: GenreOption[] }>("/api/preferences/options")
      .then((r) => setGenres(r.genres || []))
      .catch(() => {});
  }, []);

  const fetchRecs = useCallback(async () => {
    setLoading(true);
    setError("");
    const params = new URLSearchParams({
      page: String(page),
      page_size: "20",
      sort: mode === "new" && (sort === "popular" || sort === "rating") ? "match" : sort,
    });
    if (q.trim()) params.set("q", q.trim());
    if (genre) params.set("genre", genre);
    try {
      const endpoint = mode === "new" ? "/api/recommendations/new" : "/api/recommendations/existing";
      const res = await apiFetch<RecommendationResponse>(`${endpoint}?${params.toString()}`);
      setData(res);
    } catch (err: any) {
      setError(err?.message || "Could not load recommendations.");
    } finally {
      setLoading(false);
    }
  }, [mode, page, q, genre, sort]);

  useEffect(() => {
    fetchRecs();
  }, [fetchRecs]);

  const handleToggleMode = () => {
    setMode((m) => (m === "new" ? "existing" : "new"));
    setSort("match");
    setPage(1);
  };

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await apiFetch("/api/recommendations/refresh", { method: "POST" });
      setPage(1);
      await fetchRecs();
    } finally {
      setRefreshing(false);
    }
  };

  const handleToggleSave = async (book: Book) => {
    setSavingId(book.book_id);
    try {
      if (book.library_status) {
        await apiFetch(`/api/library/${encodeURIComponent(book.book_id)}`, { method: "DELETE" });
        setData((prev) =>
          prev
            ? {
                ...prev,
                items: prev.items.map((it) =>
                  it.book_id === book.book_id ? { ...it, library_status: null } : it
                ),
              }
            : prev
        );
      } else {
        await apiFetch("/api/library", {
          method: "POST",
          body: JSON.stringify({ book_id: book.book_id, status: "saved" }),
        });
        setData((prev) =>
          prev
            ? {
                ...prev,
                items: prev.items.map((it) =>
                  it.book_id === book.book_id ? { ...it, library_status: "saved" } : it
                ),
              }
            : prev
        );
      }
    } finally {
      setSavingId(null);
    }
  };

  const totalPages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1;

  return (
    <div className="min-h-screen bg-bv-bg text-bv-text">
      <Navbar />

      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        {/* Welcome banner */}
        <section className="glass-panel relative overflow-hidden rounded-3xl p-6 sm:p-8 shadow-card">
          <div className="hero-orb pointer-events-none absolute -right-12 -top-16 h-64 w-64 rounded-full opacity-75" />
          <div className="relative z-10 flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-bv-accent">
                Welcome back, {user?.name?.split(" ")[0] || "Reader"}
              </p>
              <h1 className="mt-1.5 font-display text-2xl font-extrabold sm:text-3xl">
                {mode === "new" ? "Fresh discoveries matched to your taste" : "Timeless favourites, ranked for you"}
              </h1>
              <p className="mt-1.5 max-w-2xl text-sm text-bv-muted">
                {mode === "new"
                  ? "These books are new to our collaborative model — ranked personally for you using semantic content alignment."
                  : "Explore our established catalogue with historical community ratings alongside your personalized match."}
              </p>
            </div>
            <button
              type="button"
              onClick={handleRefresh}
              disabled={refreshing}
              className="inline-flex shrink-0 items-center gap-2 self-start rounded-xl border border-bv-border bg-bv-surface px-4 py-2.5 text-sm font-semibold text-bv-text transition hover:border-bv-primary/50 sm:self-center"
            >
              <RefreshCw className={`h-4 w-4 ${refreshing ? "animate-spin text-bv-accent" : ""}`} />
              Refresh picks
            </button>
          </div>
        </section>

        {/* Section header + exact Compass toggle */}
        <div className="mt-8 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            {mode === "new" ? (
              <Sparkles className="h-5 w-5 text-bv-accent" />
            ) : (
              <Compass className="h-5 w-5 text-bv-accent" />
            )}
            <h2 className="font-display text-xl font-extrabold sm:text-2xl">
              {mode === "new" ? "Top matched new books" : "Existing books catalogue"}
            </h2>
            {data && (
              <span className="rounded-full bg-bv-elevated px-2.5 py-0.5 text-xs font-semibold text-bv-muted">
                {data.total.toLocaleString()}
              </span>
            )}
          </div>

          <button
            type="button"
            onClick={handleToggleMode}
            className="inline-flex items-center gap-2 rounded-xl border border-bv-border bg-bv-surface px-3.5 py-2 text-xs font-semibold text-bv-text transition hover:border-bv-primary/60 hover:text-bv-accent"
          >
            <Compass className="h-4 w-4 text-bv-accent" />
            {mode === "new" ? "Explore existing books" : "Back to new books"}
          </button>
        </div>

        {/* Search / filter toolbar */}
        <div className="mt-5 flex flex-col gap-3 sm:flex-row sm:items-center">
          <div className="relative flex-1">
            <Search className="absolute left-3.5 top-2.5 h-4 w-4 text-bv-muted" />
            <input
              type="text"
              value={q}
              onChange={(e) => {
                setQ(e.target.value);
                setPage(1);
              }}
              placeholder={`Search ${mode === "new" ? "new" : "existing"} books by title, author, or genre...`}
              className="w-full rounded-xl border border-bv-border bg-bv-surface py-2 pl-10 pr-4 text-sm outline-none focus:border-bv-primary"
            />
          </div>

          <select
            value={genre}
            onChange={(e) => {
              setGenre(e.target.value);
              setPage(1);
            }}
            aria-label="Filter by genre"
            className="rounded-xl border border-bv-border bg-bv-surface px-3.5 py-2 text-sm outline-none focus:border-bv-primary"
          >
            <option value="">All genres</option>
            {genres.map((g) => (
              <option key={g.name} value={g.name}>
                {g.name}
              </option>
            ))}
          </select>

          <select
            value={sort}
            onChange={(e) => {
              setSort(e.target.value);
              setPage(1);
            }}
            aria-label="Sort books"
            className="rounded-xl border border-bv-border bg-bv-surface px-3.5 py-2 text-sm outline-none focus:border-bv-primary"
          >
            <option value="match">Best match</option>
            <option value="year">Newest published</option>
            {mode === "existing" && <option value="popular">Most popular</option>}
            {mode === "existing" && <option value="rating">Highest rated</option>}
          </select>
        </div>

        {/* Personalized grid */}
        {error && (
          <div className="mt-6 rounded-2xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-400">
            {error}
          </div>
        )}

        {loading ? (
          <div className="mt-6 grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
            {Array.from({ length: 10 }).map((_, idx) => (
              <div key={idx} className="overflow-hidden rounded-2xl border border-bv-border bg-bv-surface">
                <div className="aspect-[2/3] animate-pulse bg-bv-elevated" />
                <div className="space-y-2 p-3.5">
                  <div className="h-3.5 w-3/4 animate-pulse rounded bg-bv-elevated" />
                  <div className="h-3 w-1/2 animate-pulse rounded bg-bv-elevated" />
                </div>
              </div>
            ))}
          </div>
        ) : data && data.items.length === 0 ? (
          <div className="mt-10 rounded-3xl border border-bv-border bg-bv-surface p-12 text-center">
            <p className="font-display text-lg font-bold">No matching books found</p>
            <p className="mt-1 text-sm text-bv-muted">Try clearing your search or choosing another genre.</p>
          </div>
        ) : (
          <div className="mt-6 grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
            {data?.items.map((book) => (
              <BookCard
                key={book.book_id}
                book={book}
                onToggleSave={handleToggleSave}
                saving={savingId === book.book_id}
              />
            ))}
          </div>
        )}

        {/* Pagination */}
        {data && totalPages > 1 && (
          <div className="mt-8 flex items-center justify-center gap-3">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="rounded-xl border border-bv-border bg-bv-surface px-4 py-2 text-sm font-medium transition hover:border-bv-primary/50 disabled:opacity-40"
            >
              Previous
            </button>
            <span className="text-sm text-bv-muted">
              Page <strong className="text-bv-text">{page}</strong> of {totalPages}
            </span>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="rounded-xl border border-bv-border bg-bv-surface px-4 py-2 text-sm font-medium transition hover:border-bv-primary/50 disabled:opacity-40"
            >
              Next
            </button>
          </div>
        )}

        {data?.score_note && (
          <p className="mt-8 text-center text-[11px] text-bv-muted">{data.score_note}</p>
        )}
      </main>
    </div>
  );
}
