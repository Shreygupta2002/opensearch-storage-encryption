/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
package org.opensearch.index.store.key;

import java.io.Closeable;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.function.LongSupplier;

import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.opensearch.cluster.ClusterState;
import org.opensearch.cluster.ClusterStateUpdateTask;
import org.opensearch.cluster.metadata.IndexMetadata;
import org.opensearch.cluster.routing.IndexRoutingTable;
import org.opensearch.cluster.routing.IndexShardRoutingTable;
import org.opensearch.cluster.routing.RoutingTable;
import org.opensearch.cluster.routing.ShardRouting;
import org.opensearch.cluster.routing.UnassignedInfo;
import org.opensearch.cluster.routing.allocation.decider.MaxRetryAllocationDecider;
import org.opensearch.cluster.service.ClusterService;
import org.opensearch.common.Priority;
import org.opensearch.common.settings.Setting;
import org.opensearch.common.settings.Setting.Property;
import org.opensearch.common.settings.Settings;
import org.opensearch.common.unit.TimeValue;
import org.opensearch.core.action.ActionListener;
import org.opensearch.core.index.shard.ShardId;
import org.opensearch.index.IndexModule;
import org.opensearch.index.store.CryptoDirectoryFactory;

/**
 * Retries the allocation of shards of encrypted indices that ran out of allocation retries on a key
 * error, so they recover on their own once the key provider is reachable again.
 *
 * <p>A shard opens only after its node loads the index's key: it decrypts the keyfile, or writes a new
 * one with a key the provider generates. While the key provider is unreachable, every open fails, so a
 * shard that has to open then (on a restarted node, as a new replica, or as a relocation target) fails
 * {@code index.allocation.max_retries} times in quick succession and stays unassigned. Nothing retries
 * it: {@link MasterKeyHealthMonitor} retries failed shards only after it lifts the blocks of a critical
 * key failure, and a transient one applies none. After a full cluster restart no node has a resolver for
 * the index at all, so no node-local health check covers it either.
 *
 * <p>This works from the cluster state instead, and only on the elected cluster manager. Each check finds
 * the unassigned shards of {@code cryptofs} indices whose last failure was a {@link KeyCacheException}
 * and that have used up their allocation retries. For those that are due, it resets their failure count
 * in a cluster state update and then requests a reroute, so the allocator tries them again. Only these
 * shards are reset; unlike {@code retry_failed}, shards that failed for other reasons keep their count.
 *
 * <p>Each copy being retried has its own backoff: the first retry is right away, then 1, 2, 5 and 10
 * times {@code node.store.crypto.key_failed_shard_retry_initial_backoff} (1 minute) after each retry,
 * then every 30 times it. While they are unassigned, the replicas of a shard are interchangeable in the
 * routing table, so backoffs are kept per shard role (shard id, primary or replica), one for each of its
 * copies that is recovering from a key failure: a replica that newly runs out of retries gets its first
 * retry right away, whatever the backoff of another replica of the same shard. A backoff advances only
 * when a reset was applied, and it is kept while its copy is initializing or failing again after a retry;
 * it is dropped once the copy starts, its index is deleted, or it fails for another reason. If the
 * provider is still unreachable, a retried shard fails {@code max_retries} times again, as it did before.
 *
 * <p>{@code node.store.crypto.key_failed_shard_retry_enabled} (dynamic, default true) turns it off.
 */
public final class KeyFailedShardRetrier implements Closeable {

    private static final Logger logger = LogManager.getLogger(KeyFailedShardRetrier.class);

    /** Whether the elected cluster manager retries shards stuck on a key error. Dynamic. */
    public static final Setting<Boolean> ENABLED_SETTING = Setting
        .boolSetting("node.store.crypto.key_failed_shard_retry_enabled", true, Property.NodeScope, Property.Dynamic);

    /** How often the elected cluster manager looks for shards stuck on a key error. */
    public static final Setting<TimeValue> CHECK_INTERVAL_SETTING = Setting
        .positiveTimeSetting("node.store.crypto.key_failed_shard_retry_check_interval", TimeValue.timeValueSeconds(30), Property.NodeScope);

    /**
     * The wait after a shard's first retry while it is still stuck. Later waits are 2, 5, 10 and then 30
     * times this.
     */
    public static final Setting<TimeValue> INITIAL_BACKOFF_SETTING = Setting
        .positiveTimeSetting("node.store.crypto.key_failed_shard_retry_initial_backoff", TimeValue.timeValueMinutes(1), Property.NodeScope);

    static final int[] BACKOFF_MULTIPLIERS = { 1, 2, 5, 10, 30 };

    private static final int MAX_SHARDS_LOGGED = 5;

    private final ClusterService clusterService;
    private final LongSupplier nowMillis;
    private final long checkIntervalMillis;
    private final long initialBackoffMillis;
    private final ScheduledExecutorService executor;

    private volatile boolean enabled;

    // Guarded by this: the check thread and the cluster manager's state update callbacks both use them.
    // One backoff per copy of the shard role that is being retried (see the class comment).
    private final Map<ShardRole, List<Backoff>> backoffs = new HashMap<>();
    private boolean resetInFlight;
    private boolean rerouteNeeded;

    /**
     * Creates a retrier and follows updates of {@link #ENABLED_SETTING}. It does nothing until
     * {@link #start()}.
     *
     * @param settings the node settings
     * @param clusterService the cluster service whose state is checked and updated
     */
    public KeyFailedShardRetrier(Settings settings, ClusterService clusterService) {
        this(
            ENABLED_SETTING.get(settings),
            CHECK_INTERVAL_SETTING.get(settings),
            INITIAL_BACKOFF_SETTING.get(settings),
            clusterService,
            System::currentTimeMillis
        );
        clusterService.getClusterSettings().addSettingsUpdateConsumer(ENABLED_SETTING, this::setEnabled);
    }

    KeyFailedShardRetrier(
        boolean enabled,
        TimeValue checkInterval,
        TimeValue initialBackoff,
        ClusterService clusterService,
        LongSupplier nowMillis
    ) {
        this.enabled = enabled;
        this.clusterService = clusterService;
        this.nowMillis = nowMillis;
        this.checkIntervalMillis = checkInterval.millis();
        this.initialBackoffMillis = initialBackoff.millis();
        this.executor = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread thread = new Thread(r, "encryption-key-failed-shard-retry");
            thread.setDaemon(true);
            return thread;
        });
    }

    /** Starts the periodic check. */
    public void start() {
        executor.scheduleWithFixedDelay(this::runCheck, checkIntervalMillis, checkIntervalMillis, TimeUnit.MILLISECONDS);
    }

    void setEnabled(boolean enabled) {
        this.enabled = enabled;
        logger.info("Retrying shards stuck on a key error is {}", enabled ? "enabled" : "disabled");
    }

    // A periodic task that throws is never run again, so nothing may escape it.
    private void runCheck() {
        try {
            check();
        } catch (Throwable t) {
            logger.warn("Checking for shards stuck on a key error failed", t);
        }
    }

    @Override
    public void close() {
        executor.shutdownNow();
    }

    /** One check: on the elected cluster manager, retries the shards stuck on a key error whose backoff has passed. */
    void check() {
        // Until the node has its first cluster state, there is nothing to check (and state() asserts).
        if (!enabled || clusterService.getClusterApplierService().isInitialClusterStateSet() == false) {
            clearBackoffs();
            return;
        }
        ClusterState state = clusterService.state();
        if (state == null || !state.nodes().isLocalNodeElectedClusterManager()) {
            clearBackoffs();
            return;
        }
        // Scan the routing table outside the monitor: it can be large, and the reset task's callbacks run on
        // the cluster manager's state update thread and take the monitor.
        Map<ShardRole, Integer> recovering = copiesWithKeyFailure(state);
        Map<ShardRole, Integer> stuck = countByRole(stuckShards(state));
        long now = nowMillis.getAsLong();
        ResetTask task;
        boolean reroute;
        synchronized (this) {
            retainBackoffs(recovering);
            if (resetInFlight) {
                return;
            }
            reroute = rerouteNeeded;
            task = dueResets(stuck, recovering, now);
            resetInFlight = task != null;
        }
        if (reroute) {
            reroute();
        }
        if (task == null) {
            return;
        }
        try {
            clusterService.submitStateUpdateTask("reset allocation failures of shards stuck on a key error", task);
        } catch (RuntimeException e) {
            // Not accepted, so no callback will clear it; the next check submits again.
            synchronized (this) {
                resetInFlight = false;
            }
            throw e;
        }
    }

    private synchronized void clearBackoffs() {
        backoffs.clear();
    }

    // Keeps one backoff for each copy of a role that is still recovering from a key failure (unassigned or
    // initializing, whatever its failure count). When a copy is gone, drops the backoff that has waited the
    // longest, so the copies left keep the shorter waits.
    private void retainBackoffs(Map<ShardRole, Integer> recovering) {
        backoffs.entrySet().removeIf(entry -> {
            int copies = recovering.getOrDefault(entry.getKey(), 0);
            List<Backoff> list = entry.getValue();
            while (list.size() > copies) {
                list.remove(Collections.max(list, (x, y) -> Integer.compare(x.attempts, y.attempts)));
            }
            return list.isEmpty();
        });
    }

    // Which stuck copies to reset now: per role, those not yet tracked (first retry, right away) and those
    // whose backoff has passed. Null if none.
    private ResetTask dueResets(Map<ShardRole, Integer> stuck, Map<ShardRole, Integer> recovering, long now) {
        Map<ShardRole, Plan> plans = new HashMap<>();
        for (Map.Entry<ShardRole, Integer> entry : stuck.entrySet()) {
            ShardRole role = entry.getKey();
            int stuckCopies = entry.getValue();
            List<Backoff> tracked = backoffs.getOrDefault(role, Collections.emptyList());
            int untracked = Math.max(0, recovering.getOrDefault(role, stuckCopies) - tracked.size());
            Plan plan = new Plan(Math.min(stuckCopies, untracked));
            tracked
                .stream()
                .filter(backoff -> now >= backoff.nextRetryAtMillis)
                .sorted((x, y) -> Long.compare(x.nextRetryAtMillis, y.nextRetryAtMillis))
                .limit(stuckCopies - plan.newCopies)
                .forEach(plan.due::add);
            if (plan.copies() > 0) {
                plans.put(role, plan);
            }
        }
        return plans.isEmpty() ? null : new ResetTask(plans, now);
    }

    private static final class Plan {
        final int newCopies;
        final List<Backoff> due = new ArrayList<>();

        Plan(int newCopies) {
            this.newCopies = newCopies;
        }

        int copies() {
            return newCopies + due.size();
        }
    }

    private final class ResetTask extends ClusterStateUpdateTask {
        private final Map<ShardRole, Plan> plans;
        private final long submittedAtMillis;
        private Map<ShardRole, Integer> reset = Collections.emptyMap();

        ResetTask(Map<ShardRole, Plan> plans, long submittedAtMillis) {
            super(Priority.NORMAL);
            this.plans = plans;
            this.submittedAtMillis = submittedAtMillis;
        }

        @Override
        public ClusterState execute(ClusterState currentState) {
            Map<ShardRole, Integer> limits = new HashMap<>();
            plans.forEach((role, plan) -> limits.put(role, plan.copies()));
            Map<ShardRole, Integer> resetNow = new HashMap<>();
            ClusterState newState = resetFailedAllocations(currentState, limits, resetNow);
            reset = resetNow;
            return newState;
        }

        @Override
        public void clusterStateProcessed(String source, ClusterState oldState, ClusterState newState) {
            List<String> retried = new ArrayList<>();
            int total = 0;
            synchronized (KeyFailedShardRetrier.this) {
                resetInFlight = false;
                for (Map.Entry<ShardRole, Integer> entry : reset.entrySet()) {
                    ShardRole role = entry.getKey();
                    Plan plan = plans.get(role);
                    List<Backoff> list = backoffs.computeIfAbsent(role, r -> new ArrayList<>());
                    List<Backoff> advanced = new ArrayList<>();
                    for (int i = 0; i < entry.getValue(); i++) {
                        Backoff backoff;
                        if (i < plan.newCopies || i - plan.newCopies >= plan.due.size()) {
                            backoff = new Backoff();
                        } else {
                            backoff = plan.due.get(i - plan.newCopies);
                        }
                        if (!list.contains(backoff)) {
                            list.add(backoff);
                        }
                        backoff.nextRetryAtMillis = submittedAtMillis + initialBackoffMillis * BACKOFF_MULTIPLIERS[Math
                            .min(backoff.attempts, BACKOFF_MULTIPLIERS.length - 1)];
                        backoff.attempts++;
                        advanced.add(backoff);
                    }
                    total += advanced.size();
                    for (Backoff backoff : advanced) {
                        if (retried.size() < MAX_SHARDS_LOGGED) {
                            retried.add(role + " (attempt " + backoff.attempts + ")");
                        }
                    }
                }
            }
            if (total == 0) {
                return;
            }
            logger
                .info(
                    "Reset the allocation failures of {} shard(s) of encrypted indices that ran out of retries on a key error, e.g. {}",
                    total,
                    String.join(", ", retried)
                );
            reroute();
        }

        @Override
        public void onFailure(String source, Exception e) {
            synchronized (KeyFailedShardRetrier.this) {
                resetInFlight = false;
            }
            // No backoff advanced: the next check tries again.
            logger.warn("Resetting the allocation failures of shards stuck on a key error failed", e);
        }
    }

    // Asks the allocator to assign the shards whose failure count was reset. Doesn't reset any. Uses the
    // cluster manager's own reroute service, not a transport action, so it needs no request context.
    private void reroute() {
        synchronized (this) {
            rerouteNeeded = false;
        }
        clusterService
            .getRerouteService()
            .reroute("shards stuck on a key error were reset", Priority.NORMAL, ActionListener.wrap(state -> {}, e -> {
                synchronized (KeyFailedShardRetrier.this) {
                    rerouteNeeded = true;
                }
                logger.warn("Reroute after resetting shards stuck on a key error failed; the next check retries it", e);
            }));
    }

    /**
     * Returns {@code state} with the allocation failure count of up to {@code limits} stuck copies of each
     * role reset, as {@code retry_failed} resets it, and adds the number it reset per role to {@code reset}.
     * Other shards are untouched.
     */
    static ClusterState resetFailedAllocations(ClusterState state, Map<ShardRole, Integer> limits, Map<ShardRole, Integer> reset) {
        Set<ShardRouting> selected = Collections.newSetFromMap(new IdentityHashMap<>());
        Map<ShardRole, Integer> left = new HashMap<>(limits);
        for (ShardRouting shard : stuckShards(state)) {
            ShardRole role = ShardRole.of(shard);
            int n = left.getOrDefault(role, 0);
            if (n > 0) {
                selected.add(shard);
                left.put(role, n - 1);
            }
        }
        if (selected.isEmpty()) {
            return state;
        }
        RoutingTable.Builder routing = RoutingTable.builder(state.routingTable());
        for (IndexRoutingTable indexRouting : state.routingTable()) {
            boolean changed = false;
            IndexRoutingTable.Builder indexBuilder = new IndexRoutingTable.Builder(indexRouting.getIndex());
            for (IndexShardRoutingTable shardTable : indexRouting) {
                IndexShardRoutingTable.Builder shardBuilder = new IndexShardRoutingTable.Builder(shardTable.shardId());
                for (ShardRouting shard : shardTable) {
                    if (selected.contains(shard)) {
                        shardBuilder.addShard(withFailuresReset(shard));
                        reset.merge(ShardRole.of(shard), 1, Integer::sum);
                        changed = true;
                    } else {
                        shardBuilder.addShard(shard);
                    }
                }
                indexBuilder.addIndexShard(shardBuilder.build());
            }
            if (changed) {
                routing.add(indexBuilder);
            }
        }
        return ClusterState.builder(state).routingTable(routing.build()).build();
    }

    // The same UnassignedInfo as retry_failed gives a shard (AllocationService#resetFailedAllocationCounter).
    private static ShardRouting withFailuresReset(ShardRouting shard) {
        UnassignedInfo info = shard.unassignedInfo();
        return shard
            .updateUnassigned(
                new UnassignedInfo(
                    UnassignedInfo.Reason.MANUAL_ALLOCATION,
                    info.getMessage(),
                    info.getFailure(),
                    0,
                    info.getUnassignedTimeInNanos(),
                    info.getUnassignedTimeInMillis(),
                    info.isDelayed(),
                    info.getLastAllocationStatus(),
                    Collections.emptySet()
                ),
                shard.recoverySource()
            );
    }

    /**
     * The unassigned shards of {@code cryptofs} indices whose last allocation failed on a key error and that
     * have used up {@code index.allocation.max_retries}, so the allocator won't try them again by itself.
     */
    static List<ShardRouting> stuckShards(ClusterState state) {
        List<ShardRouting> stuck = new ArrayList<>();
        forEachEncryptedShard(state, (shard, maxRetries) -> {
            UnassignedInfo info = shard.unassignedInfo();
            if (shard.unassigned()
                && info != null
                && info.getReason() == UnassignedInfo.Reason.ALLOCATION_FAILED
                && info.getNumFailedAllocations() >= maxRetries
                && isKeyFailure(info.getDetails())) {
                stuck.add(shard);
            }
        });
        return stuck;
    }

    /**
     * The number of copies per role of {@code cryptofs} shards that aren't active and whose last failure was
     * a key error: stuck, initializing after a retry, or failing again with retries left.
     */
    static Map<ShardRole, Integer> copiesWithKeyFailure(ClusterState state) {
        List<ShardRouting> copies = new ArrayList<>();
        forEachEncryptedShard(state, (shard, maxRetries) -> {
            UnassignedInfo info = shard.unassignedInfo();
            if (!shard.active() && info != null && isKeyFailure(info.getDetails())) {
                copies.add(shard);
            }
        });
        return countByRole(copies);
    }

    static Map<ShardRole, Integer> countByRole(List<ShardRouting> shards) {
        Map<ShardRole, Integer> counts = new HashMap<>();
        for (ShardRouting shard : shards) {
            counts.merge(ShardRole.of(shard), 1, Integer::sum);
        }
        return counts;
    }

    private interface ShardVisitor {
        void visit(ShardRouting shard, int maxRetries);
    }

    private static void forEachEncryptedShard(ClusterState state, ShardVisitor visitor) {
        for (IndexRoutingTable indexRouting : state.routingTable()) {
            IndexMetadata metadata = state.metadata().index(indexRouting.getIndex());
            if (metadata == null
                || !CryptoDirectoryFactory.STORE_TYPE.equals(IndexModule.INDEX_STORE_TYPE_SETTING.get(metadata.getSettings()))) {
                continue;
            }
            int maxRetries = MaxRetryAllocationDecider.SETTING_ALLOCATION_MAX_RETRY.get(metadata.getSettings());
            for (IndexShardRoutingTable shardTable : indexRouting) {
                for (ShardRouting shard : shardTable) {
                    visitor.visit(shard, maxRetries);
                }
            }
        }
    }

    /**
     * Whether an allocation failure was a {@link KeyCacheException}: by its class name when the shard failed
     * on the cluster manager itself, or by the name a failure from another node is serialized under.
     */
    static boolean isKeyFailure(String details) {
        return details != null && (details.contains(KeyCacheException.class.getSimpleName()) || details.contains("key_cache_exception"));
    }

    /** A shard id and whether the copy is its primary or a replica: the replicas of a shard share a role. */
    static final class ShardRole {
        final ShardId shardId;
        final boolean primary;

        ShardRole(ShardId shardId, boolean primary) {
            this.shardId = shardId;
            this.primary = primary;
        }

        static ShardRole of(ShardRouting shard) {
            return new ShardRole(shard.shardId(), shard.primary());
        }

        @Override
        public boolean equals(Object o) {
            if (!(o instanceof ShardRole)) {
                return false;
            }
            ShardRole other = (ShardRole) o;
            return primary == other.primary && shardId.equals(other.shardId);
        }

        @Override
        public int hashCode() {
            return Objects.hash(shardId, primary);
        }

        @Override
        public String toString() {
            return shardId + (primary ? "[p]" : "[r]");
        }
    }

    private static final class Backoff {
        int attempts;
        long nextRetryAtMillis;
    }
}
