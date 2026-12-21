import { StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { StepTitle } from '../../components/ui';

export type EntryMode = 'flightNumber' | 'route';

export default function EntryChoiceStep({ onChoose }: { onChoose: (mode: EntryMode) => void }) {
  return (
    <View>
      <StepTitle title="FlightTrack" subtitle="How late will your flight be?" />

      <TouchableOpacity style={styles.card} onPress={() => onChoose('flightNumber')}>
        <Text style={styles.cardTitle}>I have a flight number</Text>
        <Text style={styles.cardBody}>Look up a flight like DL1234 or AA100.</Text>
      </TouchableOpacity>

      <TouchableOpacity style={styles.card} onPress={() => onChoose('route')}>
        <Text style={styles.cardTitle}>Search by route and time</Text>
        <Text style={styles.cardBody}>
          Pick where you&apos;re flying and roughly when, then choose from the matching flights.
        </Text>
      </TouchableOpacity>
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    borderWidth: 1,
    borderColor: '#d6d6d6',
    borderRadius: 14,
    padding: 18,
    marginBottom: 14,
    backgroundColor: '#fafafa',
  },
  cardTitle: { fontSize: 18, fontWeight: '700', marginBottom: 4 },
  cardBody: { fontSize: 14, color: '#555' },
});
