import { useState } from 'react';
import { ScrollView, StyleSheet, View } from 'react-native';
import { predictDelay } from '../api/client';
import type { ItineraryCandidate, PredictResponse } from '../api/types';
import { friendlyError } from '../components/ui';
import { toScheduledDeparture } from '../lib/schedule';
import DateSelectStep from './steps/DateSelectStep';
import EntryChoiceStep, { type EntryMode } from './steps/EntryChoiceStep';
import FlightNumberSearchStep from './steps/FlightNumberSearchStep';
import ItineraryListStep from './steps/ItineraryListStep';
import ResultStep from './steps/ResultStep';
import RouteTimeSearchStep from './steps/RouteTimeSearchStep';

type Step = 'entry' | 'flightNumber' | 'route' | 'list' | 'date' | 'result';

/**
 * Thin step controller for the flow:
 *   entry -> (flightNumber | route) -> [list] -> date -> result
 * `list` is skipped when a flight-number search matches exactly one itinerary.
 * A back-stack (rather than hard-coded "previous" links) keeps Back correct
 * regardless of which path the user took.
 */
export default function PredictScreen() {
  const [stack, setStack] = useState<Step[]>(['entry']);
  const step = stack[stack.length - 1];

  const [itineraries, setItineraries] = useState<ItineraryCandidate[]>([]);
  const [bandHours, setBandHours] = useState<number | undefined>(undefined);
  const [itinerary, setItinerary] = useState<ItineraryCandidate | null>(null);
  const [date, setDate] = useState<Date | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);

  const [submitting, setSubmitting] = useState(false);
  const [predictError, setPredictError] = useState<string | null>(null);

  const push = (s: Step) => setStack((st) => [...st, s]);
  const back = () => setStack((st) => (st.length > 1 ? st.slice(0, -1) : st));
  const startOver = () => {
    setStack(['entry']);
    setItineraries([]);
    setBandHours(undefined);
    setItinerary(null);
    setDate(null);
    setResult(null);
    setPredictError(null);
  };

  function chooseItinerary(it: ItineraryCandidate) {
    setItinerary(it);
    setPredictError(null);
    push('date');
  }

  async function runPrediction(chosenDate: Date) {
    if (!itinerary) return;
    setSubmitting(true);
    setPredictError(null);
    try {
      const res = await predictDelay({
        airline: itinerary.airline,
        origin: itinerary.origin,
        dest: itinerary.dest,
        scheduled_departure: toScheduledDeparture(chosenDate, itinerary.dep_time_minutes),
        flight_number: itinerary.flight_number,
      });
      setDate(chosenDate);
      setResult(res);
      push('result');
    } catch (e) {
      setPredictError(friendlyError(e, 'Prediction failed.'));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <ScrollView contentContainerStyle={styles.scrollContent} keyboardShouldPersistTaps="handled">
      <View style={styles.column}>
      {step === 'entry' && (
        <EntryChoiceStep onChoose={(mode: EntryMode) => push(mode)} />
      )}

      {step === 'flightNumber' && (
        <FlightNumberSearchStep
          onBack={back}
          onFound={(found) => {
            setItineraries(found);
            setBandHours(undefined);
            if (found.length === 1) {
              chooseItinerary(found[0]);
            } else {
              push('list');
            }
          }}
        />
      )}

      {step === 'route' && (
        <RouteTimeSearchStep
          onBack={back}
          onFound={(found, band) => {
            setItineraries(found);
            setBandHours(band);
            push('list');
          }}
        />
      )}

      {step === 'list' && (
        <ItineraryListStep
          itineraries={itineraries}
          bandHours={bandHours}
          onBack={back}
          onSelect={chooseItinerary}
        />
      )}

      {step === 'date' && itinerary && (
        <DateSelectStep
          itinerary={itinerary}
          submitting={submitting}
          error={predictError}
          onBack={back}
          onPredict={runPrediction}
        />
      )}

      {step === 'result' && itinerary && date && result && (
        <ResultStep
          itinerary={itinerary}
          date={date}
          result={result}
          onBack={back}
          onStartOver={startOver}
        />
      )}
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  scrollContent: { padding: 20, paddingTop: 56, paddingBottom: 48 },
  // Phone-width column: keeps the (square-celled) calendar and list rows a
  // sensible size on wide screens such as a browser window or an iPad.
  column: { width: '100%', maxWidth: 480, alignSelf: 'center' },
});
