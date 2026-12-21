import type { ReactNode } from 'react';
import { ActivityIndicator, StyleSheet, Text, TouchableOpacity, View } from 'react-native';

export function PrimaryButton({
  label,
  onPress,
  disabled,
  loading,
}: {
  label: string;
  onPress: () => void;
  disabled?: boolean;
  loading?: boolean;
}) {
  const inactive = disabled || loading;
  return (
    <TouchableOpacity
      style={[styles.primary, inactive && styles.primaryDisabled]}
      onPress={onPress}
      disabled={inactive}
    >
      {loading ? <ActivityIndicator color="#fff" /> : <Text style={styles.primaryText}>{label}</Text>}
    </TouchableOpacity>
  );
}

export function BackLink({ onPress }: { onPress: () => void }) {
  return (
    <TouchableOpacity onPress={onPress} style={styles.back} accessibilityLabel="Back">
      <Text style={styles.backText}>‹ Back</Text>
    </TouchableOpacity>
  );
}

export function StepTitle({ title, subtitle }: { title: string; subtitle?: string }) {
  return (
    <View style={styles.titleBlock}>
      <Text style={styles.title}>{title}</Text>
      {subtitle ? <Text style={styles.subtitle}>{subtitle}</Text> : null}
    </View>
  );
}

export function ErrorText({ children }: { children: ReactNode }) {
  return <Text style={styles.error}>{children}</Text>;
}

export function friendlyError(e: unknown, fallback: string): string {
  const msg = e instanceof Error ? e.message : fallback;
  // fetch aborts/network failures usually mean Render's free tier is waking up.
  if (/abort|network|failed to fetch/i.test(msg)) {
    return 'Could not reach the server — it may be waking up from sleep. Try again in a moment.';
  }
  return msg;
}

const styles = StyleSheet.create({
  primary: {
    backgroundColor: '#1565c0',
    borderRadius: 10,
    paddingVertical: 14,
    alignItems: 'center',
    marginTop: 20,
  },
  primaryDisabled: { opacity: 0.45 },
  primaryText: { color: '#fff', fontWeight: '700', fontSize: 16 },
  back: { alignSelf: 'flex-start', paddingVertical: 6, paddingRight: 16, marginBottom: 8 },
  backText: { color: '#1565c0', fontSize: 16 },
  titleBlock: { marginBottom: 16 },
  title: { fontSize: 26, fontWeight: '700' },
  subtitle: { fontSize: 15, color: '#666', marginTop: 4 },
  error: { color: '#c62828', marginTop: 12 },
});
