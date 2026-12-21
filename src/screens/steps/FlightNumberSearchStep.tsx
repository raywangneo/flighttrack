import { useState } from 'react';
import { StyleSheet, Text, TextInput, View } from 'react-native';
import { searchByFlightNumber } from '../../api/client';
import type { ItineraryCandidate } from '../../api/types';
import { BackLink, ErrorText, friendlyError, PrimaryButton, StepTitle } from '../../components/ui';

interface Props {
  onBack: () => void;
  onFound: (itineraries: ItineraryCandidate[]) => void;
}

export default function FlightNumberSearchStep({ onBack, onFound }: Props) {
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSearch() {
    const trimmed = query.trim();
    if (!trimmed) return;
    setLoading(true);
    setError(null);
    try {
      const res = await searchByFlightNumber(trimmed);
      if (res.itineraries.length === 0) {
        setError(
          `We couldn't find ${res.airline}${res.flight_number} in recent schedules. ` +
            'Check the number, or try searching by route instead.',
        );
        return;
      }
      onFound(res.itineraries);
    } catch (e) {
      const msg = friendlyError(e, 'Search failed.');
      setError(
        msg.includes('(422)') ? 'Enter a flight number like DL1234 (airline code + number).' : msg,
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <View>
      <BackLink onPress={onBack} />
      <StepTitle title="Flight number" subtitle="Airline code followed by the number, e.g. DL1234" />

      <TextInput
        style={styles.input}
        value={query}
        onChangeText={setQuery}
        placeholder="DL1234"
        autoCapitalize="characters"
        autoCorrect={false}
        returnKeyType="search"
        onSubmitEditing={handleSearch}
      />

      <PrimaryButton label="Find flight" onPress={handleSearch} loading={loading} disabled={!query.trim()} />
      {error ? <ErrorText>{error}</ErrorText> : null}
      {loading ? <Text style={styles.hint}>The server may take up to a minute to wake up…</Text> : null}
    </View>
  );
}

const styles = StyleSheet.create({
  input: {
    borderWidth: 1,
    borderColor: '#ccc',
    borderRadius: 10,
    paddingHorizontal: 14,
    paddingVertical: 12,
    fontSize: 20,
    letterSpacing: 1,
  },
  hint: { color: '#777', marginTop: 12, fontSize: 13 },
});
