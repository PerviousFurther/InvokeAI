import type { UtilityJob } from '@features/queue/utility';

import { assertAccountScopeCurrent, type AccountScope } from '@platform/state/accountLifecycle';
import { z } from 'zod';

const admission = z.object({
  idempotencyKey: z.string().min(1),
  body: z.string().min(1),
});
const accepted = z.object({
  idempotencyKey: z.string().min(1),
  job: z.object({ itemId: z.number().int().positive(), queueId: z.string().min(1), batchId: z.string().min(1) }),
});
export type TrainingRecovery = z.infer<typeof admission> | { idempotencyKey: string; job: UtilityJob };

const key = (owner: AccountScope) => `invokeai:training:v1:${owner.accountId}`;

export class RecoveryUnavailable extends Error {}

export const readRecovery = (owner: AccountScope): TrainingRecovery | null => {
  assertAccountScopeCurrent(owner);
  try {
    const raw = window.sessionStorage.getItem(key(owner));
    return raw === null ? null : z.union([admission, accepted]).parse(JSON.parse(raw));
  } catch {
    throw new RecoveryUnavailable();
  }
};

export const saveRecovery = (owner: AccountScope, record: TrainingRecovery | null) => {
  assertAccountScopeCurrent(owner);
  try {
    if (record) {
      window.sessionStorage.setItem(key(owner), JSON.stringify(record));
    } else {
      window.sessionStorage.removeItem(key(owner));
    }
  } catch {
    throw new RecoveryUnavailable();
  }
};
