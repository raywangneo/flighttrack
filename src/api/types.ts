export type WeatherSource = 'forecast' | 'historical_average';

export type BucketName = 'on_time' | 'little_late' | 'late' | 'very_late' | 'mega_late';

export interface PredictRequest {
  airline: string;
  origin: string;
  dest: string;
  scheduled_departure: string; // ISO8601 local time at origin, no offset
  flight_number?: string; // without the airline code; needed for live mode
}

export interface InboundFlight {
  flight: string | null;
  origin: string;
  status: 'landed' | 'in_air' | 'not_departed';
  delay_minutes: number | null; // negative = early
}

export interface LiveInfo {
  inbound: InboundFlight | null; // null when no earlier flight of this airplane is known
  inbound_checked: boolean; // false when the airplane's earlier flights weren't looked up
  departed: boolean;
  departure_delay_minutes: number | null; // expected, or actual once departed
  late_probability_without_live: number;
}

export type BucketProbabilities = Record<BucketName, number>;

export interface PredictResponse {
  predicted_bucket: BucketName;
  bucket_probability: number;
  bucket_probabilities: BucketProbabilities;
  late_probability: number; // chance of arriving 15+ min late (1 - on_time)
  typical_late_probability: number; // historical share of flights that are 15+ min late
  weather_source: WeatherSource;
  model_version: string;
  caveats: string[];
  live?: LiveInfo | null; // present when the inbound airplane was taken into account
}

export interface ItineraryCandidate {
  airline: string;
  flight_number: string;
  origin: string;
  dest: string;
  dep_time_minutes: number; // minutes since local midnight at origin
  arr_time_minutes: number; // minutes since local midnight at destination
  distance_miles: number;
  elapsed_minutes: number;
  days_mask: number; // bit0=Mon .. bit6=Sun
  sample_count: number;
}

export interface FlightNumberSearchResponse {
  airline: string;
  flight_number: string;
  itineraries: ItineraryCandidate[];
}

export interface RouteSearchResponse {
  itineraries: ItineraryCandidate[];
  band_hours: number; // 1, 2 or 3 — whichever search width actually matched
}
