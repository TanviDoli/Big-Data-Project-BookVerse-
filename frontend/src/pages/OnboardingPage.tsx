import React, { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { AlertCircle, ArrowLeft, ArrowRight, Check, Search, Sparkles, Star } from "lucide-react";
import { Navbar } from "../components/Navbar";
import { BookCover } from "../components/BookCover";
import { apiFetch, ApiError } from "../lib/api";
import { useAuth } from "../context/AuthContext";
import type { Book, GenreOption } from "../types";

export function OnboardingPage() {
  const navigate = useNavigate();
  const { refreshUser } = useAuth();
  const [step, setStep] = useState(1);
  const [genres, setGenres] = useState<GenreOption[]>([]);
  const [authors, setAuthors] = useState<{ author_id: string; name: string }[]>([]);
  const [starterBooks, setStarterBooks] = useState<Book[]>([]);
  const [bookSearch, setBookSearch] = useState("");

  const [selectedGenres, setSelectedGenres] = useState<string[]>([]);
  const [selectedAuthors, setSelectedAuthors] = useState<string[]>([]);
  const [interestText, setInterestText] = useState("");
  const [ratings, setRatings] = useState<Record<string, number>>({});
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    apiFetch<{ genres: GenreOption[]; authors: { author_id: string; name: string }[]; starter_books: Book[] }>(
      "/api/preferences/options"
    )
      .then((res) => {
        setGenres(res.genres || []);
        setAuthors(res.authors || []);
        setStarterBooks(res.starter_books || []);
      })
      .catch(() => setError("Could not load preference options from server."))
      .finally(() => setLoading(false));
  }, []);

  const searchBooks = async (q: string) => {
    setBookSearch(q);
    try {
      const res = await apiFetch<{ starter_books: Book[] }>(
        `/api/preferences/options?q=${encodeURIComponent(q)}`
      );
      setStarterBooks(res.starter_books || []);
    } catch {
      // ignore
    }
  };

  const toggleGenre = (g: string) =>
    setSelectedGenres((prev) => (prev.includes(g) ? prev.filter((x) => x !== g) : [...prev, g]));

  const toggleAuthor = (a: string) =>
    setSelectedAuthors((prev) => (prev.includes(a) ? prev.filter((x) => x !== a) : [...prev, a]));

  const setBookRating = (bid: string, r: number) =>
    setRatings((prev) => {
      const next = { ...prev };
      if (next[bid] === r) delete next[bid];
      else next[bid] = r;
      return next;
    });

  const handleFinish = async () => {
    if (selectedGenres.length < 1 && Object.keys(ratings).length === 0 && !interestText.trim()) {
      setError("Pick at least one favorite genre so we can personalize your shelf.");
      return;
    }
    setSaving(true);
    setError("");
    try {
      await apiFetch("/api/preferences/onboarding", {
        method: "POST",
        body: JSON.stringify({
          favorite_genres: selectedGenres,
          favorite_authors: selectedAuthors,
          favorite_books: Object.entries(ratings)
            .filter(([, v]) => v >= 4)
            .map(([k]) => k),
          initial_ratings: ratings,
          interest_text: interestText,
        }),
      });
      await refreshUser();
      navigate("/home", { replace: true });
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not save preferences.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="min-h-screen bg-bv-bg text-bv-text">
      <Navbar />
      <main className="mx-auto max-w-4xl px-4 py-10 sm:px-6">
        <div className="glass-panel rounded-3xl p-6 sm:p-8 shadow-card">
          {/* Stepper */}
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-bv-accent">
                <Sparkles className="h-3.5 w-3.5" />
                Step {step} of 3
              </span>
              <h1 className="mt-1 font-display text-2xl font-extrabold">
                {step === 1
                  ? "What do you love reading?"
                  : step === 2
                  ? "Favourite authors & themes"
                  : "Rate a few books you know (optional)"}
              </h1>
            </div>
            <div className="flex gap-2">
              {[1, 2, 3].map((s) => (
                <div
                  key={s}
                  className={`h-2 w-10 rounded-full transition ${
                    s <= step ? "bg-gradient-to-r from-bv-primary to-bv-accent" : "bg-bv-elevated"
                  }`}
                />
              ))}
            </div>
          </div>

          {error && (
            <div className="mt-5 flex items-center gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-sm text-rose-400">
              <AlertCircle className="h-4 w-4 shrink-0" />
              {error}
            </div>
          )}

          {loading ? (
            <div className="py-16 text-center text-sm text-bv-muted">Loading real catalogue choices...</div>
          ) : step === 1 ? (
            <div className="mt-6">
              <p className="text-sm text-bv-muted">Choose at least 1 genre (3+ gives even sharper recommendations).</p>
              <div className="mt-4 flex flex-wrap gap-2.5">
                {genres.map((g) => {
                  const active = selectedGenres.includes(g.name);
                  return (
                    <button
                      key={g.name}
                      type="button"
                      onClick={() => toggleGenre(g.name)}
                      className={`inline-flex items-center gap-1.5 rounded-2xl border px-4 py-2 text-sm font-medium transition ${
                        active
                          ? "border-bv-primary bg-bv-primary text-white shadow-glow"
                          : "border-bv-border bg-bv-elevated text-bv-text hover:border-bv-primary/50"
                      }`}
                    >
                      {active && <Check className="h-3.5 w-3.5" />}
                      {g.name}
                    </button>
                  );
                })}
              </div>
            </div>
          ) : step === 2 ? (
            <div className="mt-6 space-y-6">
              <div>
                <label className="block text-sm font-semibold">Describe your ideal read (optional)</label>
                <p className="mt-0.5 text-xs text-bv-muted">
                  e.g. &ldquo;Atmospheric sci-fi mysteries with found family and clever worldbuilding&rdquo;
                </p>
                <textarea
                  rows={3}
                  value={interestText}
                  onChange={(e) => setInterestText(e.target.value)}
                  maxLength={600}
                  placeholder="Share moods, themes, pacing, or topics you enjoy..."
                  className="mt-2 w-full rounded-2xl border border-bv-border bg-bv-elevated p-3.5 text-sm outline-none focus:border-bv-primary"
                />
              </div>

              <div>
                <label className="block text-sm font-semibold">Authors you enjoy (optional)</label>
                <div className="mt-3 flex flex-wrap gap-2">
                  {authors.slice(0, 28).map((a) => {
                    const active = selectedAuthors.includes(a.name);
                    return (
                      <button
                        key={a.author_id}
                        type="button"
                        onClick={() => toggleAuthor(a.name)}
                        className={`rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                          active
                            ? "border-bv-primary bg-bv-primary/20 text-bv-accent"
                            : "border-bv-border bg-bv-elevated text-bv-muted hover:text-bv-text"
                        }`}
                      >
                        {a.name}
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          ) : (
            <div className="mt-6">
              <div className="relative mb-4">
                <Search className="absolute left-3.5 top-3 h-4 w-4 text-bv-muted" />
                <input
                  type="text"
                  value={bookSearch}
                  onChange={(e) => searchBooks(e.target.value)}
                  placeholder="Search familiar books to rate..."
                  className="w-full rounded-xl border border-bv-border bg-bv-elevated py-2.5 pl-10 pr-4 text-sm outline-none focus:border-bv-primary"
                />
              </div>
              <p className="mb-3 text-xs text-bv-muted">
                Rated {Object.keys(ratings).length} book(s). Ratings refine your personalized factor immediately.
              </p>
              <div className="grid max-h-[380px] grid-cols-1 gap-3 overflow-y-auto pr-1 sm:grid-cols-2">
                {starterBooks.slice(0, 18).map((b) => {
                  const r = ratings[b.book_id] || 0;
                  return (
                    <div
                      key={b.book_id}
                      className="flex items-center gap-3 rounded-2xl border border-bv-border bg-bv-elevated p-2.5"
                    >
                      <BookCover
                        src={b.cover_url}
                        title={b.title}
                        author={b.authors?.[0]}
                        className="h-16 w-11 shrink-0 rounded-lg"
                      />
                      <div className="min-w-0 flex-1">
                        <p className="line-clamp-1 text-xs font-bold">{b.title}</p>
                        <p className="line-clamp-1 text-[11px] text-bv-muted">{b.authors?.[0]}</p>
                        <div className="mt-1.5 flex items-center gap-1">
                          {[1, 2, 3, 4, 5].map((star) => (
                            <button
                              key={star}
                              type="button"
                              onClick={() => setBookRating(b.book_id, star)}
                              aria-label={`Rate ${b.title} ${star} stars`}
                              className="p-0.5"
                            >
                              <Star
                                className={`h-4 w-4 transition ${
                                  star <= r ? "fill-amber-400 text-amber-400" : "text-bv-muted/40 hover:text-amber-400/70"
                                }`}
                              />
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Footer controls */}
          <div className="mt-8 flex items-center justify-between border-t border-bv-border pt-5">
            <button
              type="button"
              disabled={step === 1}
              onClick={() => setStep((s) => Math.max(1, s - 1))}
              className="inline-flex items-center gap-1.5 rounded-xl border border-bv-border px-4 py-2 text-sm font-medium text-bv-muted transition hover:text-bv-text disabled:opacity-40"
            >
              <ArrowLeft className="h-4 w-4" />
              Back
            </button>

            {step < 3 ? (
              <button
                type="button"
                onClick={() => {
                  if (step === 1 && selectedGenres.length === 0) {
                    setError("Please select at least one genre to continue.");
                    return;
                  }
                  setError("");
                  setStep((s) => s + 1);
                }}
                className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-bv-primary to-bv-accent px-6 py-2.5 text-sm font-bold text-white shadow-glow transition hover:opacity-95"
              >
                Continue
                <ArrowRight className="h-4 w-4" />
              </button>
            ) : (
              <button
                type="button"
                disabled={saving}
                onClick={handleFinish}
                className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-bv-primary to-bv-accent px-6 py-2.5 text-sm font-bold text-white shadow-glow transition hover:opacity-95 disabled:opacity-60"
              >
                {saving ? "Personalizing your shelf..." : "Show my new books"}
                <Sparkles className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
