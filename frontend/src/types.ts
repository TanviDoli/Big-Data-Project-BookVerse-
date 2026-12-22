export interface User {
  user_id: string;
  name: string;
  email: string;
  role: "user" | "admin";
  onboarding_completed: boolean;
  theme_preference?: "dark" | "light";
  created_at?: string;
}

export interface Book {
  book_id: string;
  title: string;
  description?: string;
  authors: string[];
  genres: string[];
  series?: string[];
  isbn?: string;
  isbn13?: string;
  publication_year?: number | null;
  publisher?: string;
  language_code?: string;
  num_pages?: number | null;
  format?: string;
  cover_url?: string;
  has_valid_cover?: boolean;
  catalogue_type: "new" | "existing";
  status?: string;
  is_active?: boolean;
  historical_avg_rating?: number | null;
  historical_ratings_count?: number;
  website_avg_rating?: number | null;
  website_ratings_count?: number;
  raw_score?: number;
  relative_match?: number | null;
  library_status?: LibraryStatus | null;
  user_rating?: number | null;
  similarity?: number;
  factor_meta?: {
    source: string;
    rank: number;
    model_version: string;
    mapping_version: string;
    validation_status: string;
  } | null;
}

export type LibraryStatus = "saved" | "want_to_read" | "currently_reading" | "completed";

export interface RecommendationResponse {
  items: Book[];
  total: number;
  page: number;
  page_size: number;
  catalogue_type: "new" | "existing";
  model_version: string;
  factor_source: string;
  warm_explicit_rating_count: number;
  is_personalized: boolean;
  score_note: string;
  cache_hit: boolean;
  latency_ms: number;
}

export interface UserPreferences {
  favorite_genres: string[];
  favorite_authors: string[];
  favorite_books: string[];
  interest_text: string;
}

export interface GenreOption {
  name: string;
  book_count: number;
}
