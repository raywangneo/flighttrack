import { Picker } from '@react-native-picker/picker';
import { useEffect, useState } from 'react';
import { ActivityIndicator, StyleSheet, Text, View } from 'react-native';
import { getAirports, searchByRoute } from '../../api/client';
import type { ItineraryCandidate } from '../../api/types';
import { BackLink, ErrorText, friendlyError, PrimaryButton, StepTitle } from '../../components/ui';
import { formatMinutes, timeSlots } from '../../lib/schedule';

interface Props {
  onBack: () => void;
  onFound: (itineraries: ItineraryCandidate[], bandHours: number) => void;
}

const SLOTS = timeSlots();
const DEFAULT_SLOT_MINUTES = 12 * 60; // noon

export default function RouteTimeSearchStep({ onBack, onFound }: Props) {
  const [airports, setAirports] = useState<string[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [origin, setOrigin] = useState('');
  const [dest, setDest] = useState('');
  const [slotMinutes, setSlotMinutes] = useState(DEFAULT_SLOT_MINUTES);

  const [searching, setSearching] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadAirports() {
    setLoadError(null);
    try {
      const list = await getAirports();
      setAirports(list);
      // Sensible, distinct defaults so the form is immediately submittable.
      setOrigin((o) => o || (list.includes('ATL') ? 'ATL' : list[0] ?? ''));
      setDest((d) => d || (list.includes('JFK') ? 'JFK' : list[1] ?? list[0] ?? ''));
    } catch (e) {
      setLoadError(friendlyError(e, 'Could not load airports.'));
    }
  }

  useEffect(() => {
    loadAirports();
  }, []);

  async function handleSearch() {
    if (origin === dest) {
      setError('Origin and destination must be different airports.');
      return;
    }
    setSearching(true);
    setError(null);
    try {
      const res = await searchByRoute(origin, dest, slotMinutes);
      if (res.itineraries.length === 0) {
        setError(
          `No flights found from ${origin} to ${dest} within 3 hours of ${formatMinutes(slotMinutes)}. ` +
            'Try a different time, or check the airports.',
        );
        return;
      }
      onFound(res.itineraries, res.band_hours);
    } catch (e) {
      setError(friendlyError(e, 'Search failed.'));
    } finally {
      setSearching(false);
    }
  }

  if (!airports) {
    return (
      <View>
        <BackLink onPress={onBack} />
        {loadError ? (
          <>
            <ErrorText>{loadError}</ErrorText>
            <PrimaryButton label="Try again" onPress={loadAirports} />
          </>
        ) : (
          <View style={styles.centered}>
            <ActivityIndicator size="large" />
            <Text style={styles.hint}>Waking up the server…</Text>
          </View>
        )}
      </View>
    );
  }

  return (
    <View>
      <BackLink onPress={onBack} />
      <StepTitle title="Route and time" subtitle="We'll show flights within an hour either side." />

      <Text style={styles.label}>From</Text>
      <View style={styles.pickerWrapper}>
        <Picker selectedValue={origin} onValueChange={setOrigin}>
          {airports.map((a) => (
            <Picker.Item key={a} label={a} value={a} />
          ))}
        </Picker>
      </View>

      <Text style={styles.label}>To</Text>
      <View style={styles.pickerWrapper}>
        <Picker selectedValue={dest} onValueChange={setDest}>
          {airports.map((a) => (
            <Picker.Item key={a} label={a} value={a} />
          ))}
        </Picker>
      </View>

      <Text style={styles.label}>Around what time? (local time at departure airport)</Text>
      <View style={styles.pickerWrapper}>
        <Picker selectedValue={slotMinutes} onValueChange={(v) => setSlotMinutes(Number(v))}>
          {SLOTS.map((s) => (
            <Picker.Item key={s.minutes} label={s.label} value={s.minutes} />
          ))}
        </Picker>
      </View>

      <PrimaryButton label="Show flights" onPress={handleSearch} loading={searching} />
      {error ? <ErrorText>{error}</ErrorText> : null}
    </View>
  );
}

const styles = StyleSheet.create({
  centered: { alignItems: 'center', justifyContent: 'center', gap: 12, paddingVertical: 40 },
  hint: { color: '#666' },
  label: { fontSize: 13, fontWeight: '600', color: '#444', marginTop: 14, marginBottom: 4 },
  pickerWrapper: { borderWidth: 1, borderColor: '#ddd', borderRadius: 10, overflow: 'hidden' },
});
