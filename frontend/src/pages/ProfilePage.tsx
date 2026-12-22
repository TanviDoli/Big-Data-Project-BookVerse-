import React, { useEffect, useState } from "react";
import { Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Check, CheckCircle2, Lock, Sparkles, Star, User as UserIcon } from "lucide-react";
import { Navbar } from "../components/Navbar";
import { apiFetch, ApiError } from "../lib/api";
import { useAuth } from "../context/AuthContext";
import { useTheme } from "../context/ThemeContext";
import type { GenreOption, UserPreferences } from "../types";

export function ProfilePage() {
  const { user, refreshUser } = useAuth();
  const { theme, setTheme } = useTheme();
  const [profile, setProfile] = useState<any>(null);
  const [genres, setGenres] = useState<GenreOption[]>([]);
  const [favGenres, setFavGenres] = useState<string[]>([]);
  const [interestText, setInterestText] = useState("");
  const [name, setName] = useState(user?.name || "");
  const [history, setHistory] = useState<any[]>([]);
  const [pwForm, setPwForm] = useState({ current_password: "", new_password: "" });
  const [toast, setToast] = useState("");
  const [saving, setSaving] = useState(false);

  const showToast = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(""), 3500);
  };

  useEffect(() => {
    Promise.all([
      apiFetch("/api/users/me"),
      apiFetch<{ genres: GenreOption[] }>("/api/preferences/options"),
      apiFetch("/api/ratings/history"),
    ]).then(([p, opts, h]) => {
      setProfile(p);
      setGenres(opts.genres || []);
      setFavGenres(p.preferences?.favorite_genres || []);
      setInterestText(p.preferences?.interest_text || "");
      setName(p.user?.name || "");
      setHistory(h.items || []);
    });
  }, []);

  const toggleGenre = (g: string) =>
    setFavGenres((prev) => (prev.includes(g) ? prev.filter((x) => x !== g) : [...prev, g]));

  const savePreferences = async () => {
    setSaving(true);
    try {
      const prefs: UserPreferences = {
        favorite_genres: favGenres,
        favorite_authors: profile?.preferences?.favorite_authors || [],
        favorite_books: profile?.preferences?.favorite_books || [],
        interest_text: interestText,
      };
      await apiFetch("/api/preferences/me", { method: "PUT", body: JSON.stringify(prefs) });
      await apiFetch("/api/users/me", {
        method: "PATCH",
        body: JSON.stringify({ name, theme_preference: theme }),
      });
      await refreshUser();
      const fresh = await apiFetch("/api/users/me");
      setProfile(fresh);
      showToast("Preferences saved & recommendations refreshed!");
    } catch (e: any) {
      showToast(e instanceof ApiError ? e.message : "Could not save preferences.");
    } finally {
      setSaving(false);
    }
  };

  const changePassword = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      await apiFetch("/api/auth/change-password", {
        method: "POST",
        body: JSON.stringify(pwForm),
      });
      setPwForm({ current_password: "", new_password: "" });
      showToast("Password updated.");
    } catch (err: any) {
      showToast(err?.message || "Password update failed.");
    }
  };

  const ratingDistData = [1, 2, 3, 4, 5].map((star) => ({
    star: `${star}★`,
    count: Number(profile?.stats?.rating_distribution?.[String(star)] || 0),
  }));
  const topGenresData = profile?.stats?.top_rated_genres || [];

  return (
    <div className="min-h-screen bg-bv-bg text-bv-text">
      <Navbar />
      <main className="mx-auto max-w-6xl px-4 py-8 sm:px-6 lg:px-8">
        {toast && (
          <div className="fixed bottom-6 right-6 z-50 flex items-center gap-2 rounded-2xl border border-bv-primary/40 bg-bv-surface px-4 py-3 text-sm font-medium shadow-card">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            {toast}
          </div>
        )}

        <div className="flex items-center gap-3">
          <UserIcon className="h-6 w-6 text-bv-accent" />
          <h1 className="font-display text-3xl font-extrabold">Profile &amp; Preferences</h1>
        </div>

        {/* Real summary metrics */}
        <div className="mt-6 grid grid-cols-2 gap-4 sm:grid-cols-4">
          {[
            ["Library Items", profile?.stats?.total_library_items ?? 0],
            ["Books Completed", profile?.stats?.library_counts?.completed ?? 0],
            ["Books Rated", profile?.stats?.ratings_count ?? 0],
            ["Average Rating", profile?.stats?.avg_rating ? `${profile.stats.avg_rating} / 5` : "—"],
          ].map(([label, val]) => (
            <div key={label as string} className="glass-panel rounded-2xl p-5">
              <p className="text-xs font-medium text-bv-muted">{label}</p>
              <p className="mt-1 font-display text-2xl font-extrabold">{val}</p>
            </div>
          ))}
        </div>

        <div className="mt-6 grid gap-6 lg:grid-cols-12">
          {/* Edit preferences */}
          <section className="glass-panel rounded-3xl p-6 lg:col-span-7">
            <h2 className="font-display text-lg font-bold">Account &amp; reading preferences</h2>
            <p className="mt-1 text-xs text-bv-muted">
              Updating your genres or interests immediately refreshes your personalized recommendations.
            </p>

            <div className="mt-4 grid gap-4 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-xs font-semibold text-bv-muted">Name</label>
                <input
                  type="text"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  className="w-full rounded-xl border border-bv-border bg-bv-elevated px-3.5 py-2 text-sm outline-none focus:border-bv-primary"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-semibold text-bv-muted">Email</label>
                <input
                  type="email"
                  disabled
                  value={user?.email || ""}
                  className="w-full rounded-xl border border-bv-border bg-bv-elevated/50 px-3.5 py-2 text-sm text-bv-muted"
                />
              </div>
            </div>

            <div className="mt-5">
              <label className="mb-2 block text-xs font-semibold text-bv-muted">Favorite genres</label>
              <div className="flex flex-wrap gap-2">
                {genres.map((g) => {
                  const active = favGenres.includes(g.name);
                  return (
                    <button
                      key={g.name}
                      type="button"
                      onClick={() => toggleGenre(g.name)}
                      className={`inline-flex items-center gap-1 rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                        active
                          ? "border-bv-primary bg-bv-primary text-white"
                          : "border-bv-border bg-bv-elevated text-bv-muted hover:text-bv-text"
                      }`}
                    >
                      {active && <Check className="h-3 w-3" />}
                      {g.name}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="mt-5">
              <label className="mb-1 block text-xs font-semibold text-bv-muted">Reading interests</label>
              <textarea
                rows={3}
                value={interestText}
                onChange={(e) => setInterestText(e.target.value)}
                className="w-full rounded-xl border border-bv-border bg-bv-elevated p-3 text-sm outline-none focus:border-bv-primary"
                placeholder="Themes, moods, or worlds you enjoy..."
              />
            </div>

            <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2 text-xs">
                <span className="text-bv-muted">Theme:</span>
                {(["dark", "light"] as const).map((t) => (
                  <button
                    key={t}
                    type="button"
                    onClick={() => setTheme(t)}
                    className={`rounded-lg border px-3 py-1 capitalize ${
                      theme === t ? "border-bv-primary bg-bv-primary/20 text-bv-accent" : "border-bv-border text-bv-muted"
                    }`}
                  >
                    {t}
                  </button>
                ))}
              </div>

              <button
                type="button"
                disabled={saving}
                onClick={savePreferences}
                className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-bv-primary to-bv-accent px-5 py-2.5 text-sm font-bold text-white shadow-glow transition hover:opacity-95 disabled:opacity-60"
              >
                <Sparkles className="h-4 w-4" />
                {saving ? "Updating..." : "Save & recalculate"}
              </button>
            </div>
          </section>

          {/* Real charts + security */}
          <div className="space-y-6 lg:col-span-5">
            <section className="glass-panel rounded-3xl p-6">
              <h2 className="font-display text-lg font-bold">Your rating distribution</h2>
              {profile?.stats?.ratings_count ? (
                <div className="mt-4 h-44 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={ratingDistData}>
                      <XAxis dataKey="star" stroke="#9A98B3" fontSize={12} tickLine={false} axisLine={false} />
                      <YAxis allowDecimals={false} stroke="#9A98B3" fontSize={11} tickLine={false} axisLine={false} />
                      <Tooltip
                        contentStyle={{ background: "#191923", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 12 }}
                      />
                      <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                        {ratingDistData.map((_, idx) => (
                          <Cell key={idx} fill={idx >= 3 ? "#7955DC" : "#A78BFA"} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="mt-4 text-sm text-bv-muted">Rate books to see your personal rating breakdown here.</p>
              )}

              {topGenresData.length > 0 && (
                <div className="mt-4 space-y-2 border-t border-bv-border pt-4">
                  <p className="text-xs font-semibold text-bv-muted">Top genres you&apos;ve rated</p>
                  {topGenresData.slice(0, 5).map((g: any) => (
                    <div key={g.genre} className="flex items-center justify-between text-xs">
                      <span className="truncate text-bv-text">{g.genre}</span>
                      <span className="font-semibold text-bv-accent">{g.count}</span>
                    </div>
                  ))}
                </div>
              )}
            </section>

            <section className="glass-panel rounded-3xl p-6">
              <div className="flex items-center gap-2">
                <Lock className="h-4 w-4 text-bv-accent" />
                <h2 className="font-display text-lg font-bold">Change password</h2>
              </div>
              <form onSubmit={changePassword} className="mt-4 space-y-3">
                <input
                  type="password"
                  required
                  placeholder="Current password"
                  value={pwForm.current_password}
                  onChange={(e) => setPwForm((p) => ({ ...p, current_password: e.target.value }))}
                  className="w-full rounded-xl border border-bv-border bg-bv-elevated px-3.5 py-2 text-sm outline-none focus:border-bv-primary"
                />
                <input
                  type="password"
                  required
                  minLength={8}
                  placeholder="New password (min 8 chars)"
                  value={pwForm.new_password}
                  onChange={(e) => setPwForm((p) => ({ ...p, new_password: e.target.value }))}
                  className="w-full rounded-xl border border-bv-border bg-bv-elevated px-3.5 py-2 text-sm outline-none focus:border-bv-primary"
                />
                <button
                  type="submit"
                  className="rounded-xl border border-bv-border bg-bv-surface px-4 py-2 text-xs font-semibold transition hover:border-bv-primary/60"
                >
                  Update password
                </button>
              </form>
            </section>
          </div>
        </div>

        {/* Rating history */}
        <section className="glass-panel mt-6 rounded-3xl p-6">
          <h2 className="font-display text-lg font-bold">Rating history</h2>
          {history.length === 0 ? (
            <p className="mt-2 text-sm text-bv-muted">No ratings recorded yet.</p>
          ) : (
            <div className="mt-4 divide-y divide-bv-border">
              {history.slice(0, 20).map((item) => (
                <div key={item.book_id} className="flex items-center justify-between gap-4 py-3 text-sm">
                  <div className="min-w-0">
                    <p className="truncate font-semibold">{item.book?.title || item.book_id}</p>
                    <p className="truncate text-xs text-bv-muted">{item.book?.authors?.[0]}</p>
                  </div>
                  <span className="inline-flex shrink-0 items-center gap-1 font-bold text-amber-400">
                    <Star className="h-4 w-4 fill-amber-400" />
                    {item.rating}
                  </span>
                </div>
              ))}
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
