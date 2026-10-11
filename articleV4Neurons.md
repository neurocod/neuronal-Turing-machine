# Neural Turing Machine with Hippocampus-Inspired Internal Memory

**Konstantine Kozachuk** Independent researcher, Kyiv, Ukraine [neurocod@gmail.com](mailto:neurocod@gmail.com)


## Abstract

This paper presents an activation-threshold explicitly-linked neural network augmented with a hippocampus-inspired memory model. Together, these components implement a Turing-machine–like computational system with internal memory represented directly within the neural substrate.

Unlike previous neural approaches to Turing machine emulation — where the memory tape is either implemented as an external structure, or, in the case of internal memory, represented by single neurons — the proposed model stores memory internally using small fixed-size **clusters of plain neurons**. Each cluster represents one tape cell. The tape head itself is not maintained as an external pointer: it lives as the activation of a dedicated `nHead` neuron inside one of the clusters, and tape shifts are carried out by ordinary neural propagation rather than by external control code. This design increases behavioral flexibility, enables direct control over memory traversal and execution during inference, and keeps all control flow inside the same neural substrate.

The paper focuses exclusively on inference-time computation; training mechanisms are intentionally excluded and left for future work. We demonstrate the model on two tasks: (i) a symbol-counting algorithm over a memorized sequence, and (ii) legal chess move enumeration from a sequence of moves encoded as natural language notation. Both tasks are executed entirely within the neural substrate without external memory or symbolic lookup tables.

## Introduction

Prior approaches to neural Turing machine emulation and theoretical Turing completeness are surveyed in the Related Work section. Instead of representing a tape cell by a single neuron, the hippocampus stores information in a **group of neurons** (a hippocampal cluster). Storing memory as clusters of plain neurons within the network substrate, rather than as external tape cells or single neurons, offers three motivations. First, it enables applying standard neural operations—such as weight adaptation and learning—directly to the memory content; this direction is left for future work. Second, it represents a step toward biological plausibility. Third, it opens a path toward replacing the ever-growing key–value caches of transformer-like models with a bounded neural memory that can be continuously compressed through forgetting and consolidation.

**On hand-constructed weights versus learning.** The network presented here is *constructed* rather than *trained*: weights and connections are written by hand through a C++ domain-specific language. We emphasize that this does not make the system a graph interpreter rather than a neural architecture. The computational substrate is uniform — a single neuron type with threshold, activation, and weighted directed links, propagating through the standard "fire if active, accumulate into successors" rule (Section "Simplified hippocampus model"). Whether the weights arise from gradient descent, a Hebbian rule, or a hand-written DSL does not change the substrate; it changes only the provenance of the parameters. Our use of a DSL plays the same role as the hand-set rational weights in Siegelmann & Sontag \[8\] and the fixed-parameter neuron-allocation rule in Chung & Siegelmann \[9\]: it gives a **constructive existence proof** that the substrate, on its own, is expressive enough to host a Turing machine with internal tape and neuronally driven head. By design, the same substrate admits standard learning rules acting on the same `Link::b` weights; integrating those rules with the hippocampal memory and reporting trained behaviour is the subject of follow-up work, as indicated in Future Work.

## Related Work

**External-memory neural Turing machines.** The dominant line of work augments a neural controller with an *external* differentiable memory. Graves et al. \[1\] introduced the Neural Turing Machine (NTM), where attentional read/write heads access a separate memory tape and the full system is trained end-to-end via gradient descent. This was extended by the Differentiable Neural Computer \[2\], which adds content-based addressing and temporal link matrices to a larger external memory. Weston et al. \[3\] propose Memory Networks — a QA architecture that stores facts in a long-term external memory bank and chains multiple supporting memories to answer complex questions. Stack- and queue-augmented RNNs \[4, 5\] equip recurrent networks with differentiable external pushdown stores; Kurach et al. \[6\] similarly introduce pointer-based random-access to an external variable-size tape. Mali et al. \[7\] augment RNNs with an external differentiable stack specifically to improve recognition of context-free grammars, demonstrating generalization on sequences up to length 160. In all of these approaches, the memory structure exists *outside* the network weights.

**Theoretical results on Turing completeness.** Siegelmann & Sontag \[8\] proved that a properly configured analog RNN with rational weights can simulate a Universal Turing Machine, encoding the tape implicitly in the network's real-valued activations. This result is existential; it does not provide a constructive or biologically motivated architecture.

**Internal growing-memory networks.** Closest to the present work is Chung & Siegelmann \[9\], where each new tape cell is represented by the creation of a *new neuron* with fixed parameters inside the network — so the tape already resides within the neural substrate. Our model extends this idea: instead of a single neuron per cell, the hippocampus allocates a small **cluster of plain neurons** per memory record, enabling richer internal representations, neural rather than external control of the tape head, and — in future work — direct application of learning rules to stored memories.

## Background: Biological Hippocampal Function

Both artificial and biological neural networks require multiple repetitions of the same training samples in order to learn.

In artificial models, this requirement is dictated by the need for mathematical convergence. If a neural network adjusts its weights using small incremental updates, a single exposure is insufficient to form a stable memory. Conversely, if the network performs large updates, a single adjustment may destabilize and overwrite other, weakly related memories.

In biological neural networks, these considerations are further constrained by biological limitations: protein structures require time for activation and consolidation of changes, and neural connectivity itself is limited. As a result, an additional mechanism - the hippocampus - was required to enable one-shot learning of events.

There exist highly detailed mathematical models of the hippocampus that describe its various subregions (Parahippocampal cortex, Dentate Gyrus, CA1, CA3, Subiculum, Entorhinal Cortex) and are sufficiently accurate to support the development of biological neural prostheses. However, for the purposes of this work, we consider the most simplified model possible.

One hippocampal region receives inputs from other brain structures. The overall activity of the brain is projected onto this region with limited precision, forming a large embedding. (Here, the term “embedding” is used to denote a neural activity pattern representing the current global brain state). This embedding is then transmitted to another region which, due to its internal topology, expands the dimensionality of the embedding and brings different parts of the original embedding closer together in various combinations.

Another hippocampal region periodically stores active embeddings into an internal cache. The hippocampus then operates in several distinct modes. In addition to embedding memorization, there exists a learning mode: during slow-wave sleep phases at night, the hippocampus unpacks these embeddings and projects them back onto the global neural network.

This “embedding cache” retains information for durations ranging from days to several tens of days, depending on importance, and during this time it periodically retransmits stored information back to the global network. In response to these repetitions, the neural network strengthens synapses between the corresponding neurons and gradually restructures itself to incorporate the new information. In this mode, the hippocampus can be interpreted as functionally equivalent to sending training batches to the neural network.

As an additional mechanism, the neural network also exhibits plasticity in the form of slow growth of new connections, which become stabilized if suitable target neurons are found.

Another important operational mode is the emulation of a network state in which the required neurons and connections already exist. If the brain had to wait for sleep in order to repeatedly strengthen connections, then once attention shifted away from the current situation, we would only be able to recall it after sleep - on the following day or even later. Instead, the embedding cache can retrieve the required sequences of activations as if the neural network had already been trained.

## Simplified hippocampus model

In artificial neural networks, we are not constrained by biological topology. As a result, there is no strict need for dedicated regions responsible for compression and expansion of embeddings of different dimensionalities. When working with explicitly-linked neural networks - where the connectivity topology is not fixed but can be reorganized arbitrarily - we can directly assemble the required memories “on demand”.

Throughout this work, the term *Neural Network* is used to refer to conventional architectures. When biologically inspired functional subsystems - such as a hippocampus - are incorporated, the corresponding classes include the suffix *Brain* to reflect their extended role.

We begin with pseudocode and then present the chain of reasoning that leads to the final implementation described in \[10\].

The entire network — both cortex and hippocampus — is built from a single neuron type:

```
class Neuron {  
public:  
    float act = 0; // activation  
    float thr = 1; // threshold  
    std::vector<Link*> _linksOut;  
    std::vector<Link*> _linksIn;  
    bool _sent = false;  
    bool isActive() const { return act >= thr; }  
    void send() {  
        _sent = true;  
        for (Link* link : _linksOut)  
            link->_target.act += link->b;  
    }  
    void sendBack() {  
        for (const Link* link : _linksIn)  
            link->_source.act += link->back * link->_source.thr;  
    }  
};  
class Link {  
public:  
    Neuron& _source;  
    Neuron& _target;  
    float b = 1;    // bias (the connection weight)  
    float back = 0; // signal sent backwards from an active target to its source  
};
```

In this case, we can immediately create a neuron that stores connections to currently active neurons. This approach resembles the mechanism described in \[9\].

However, in order to implement additional operational modes of the hippocampus and — more importantly — to make tape traversal itself a neural operation, we group hippocampal neurons into fixed-size clusters of six plain neurons:

```
struct HippoCluster {  
    Neuron* nIn;    // recognition input: collects activation from the current cortical state  
    Neuron* nPrev;  // previous-cycle partner; carries the temporal rails into nHead  
    Neuron* nHead;  // active => this cluster is the current tape head  
    Neuron* nDown;  // re-projects the stored embedding back to cortex  
    Neuron* nLeft;  // fires when nHead is active and global _shiftLeft fires  
    Neuron* nRight; // fires when nHead is active and global _shiftRight fires  
};
```

None of these six neurons is structurally different from a plain cortical neuron — they are all instances of `Neuron`. The `HippoCluster` struct is purely a packaging convenience that guarantees the six neurons are allocated together and have a stable internal arrangement that the rest of the system can reason about.

A single such cluster stores one tape cell. Allocating

```
HippoCluster* cluster = new HippoCluster();
```

corresponds to the biological analogy of “finding an unused cluster within the hippocampal cache, or a cluster whose data have already been processed in previous days and are ready to be overwritten with new information”.

The intra-cluster wiring is fixed and identical for every cluster:

```
link(nc.nHead, nc.nDown);            // context re-projection on context switch  
link(nc.nHead, nc.nLeft);            // nLeft sits downstream of nHead  
link(nc.nHead, nc.nRight);           // nRight sits downstream of nHead  
link(nc.nIn,   nc.nHead);            // recognition can re-mark the head  
linkAnd(_shiftLeft,  nc.nLeft);      // AND-gate: nLeft needs nHead AND global _shiftLeft  
linkAnd(_shiftRight, nc.nRight);     // AND-gate: nRight needs nHead AND global _shiftRight  
linkAnd(_activateMemory, nc.nDown);  // AND-gate: re-project only when _activateMemory fires  
link(nc.nPrev, nc.nHead)->b = 1.1f;  // temporal self-rail keeps the head active; bias>1 wins hardmax
```

`nLeft` and `nRight` are configured with thresholds and link weights such that they fire only when **both** their local `nHead` is active **and** the global `\_shiftLeft` (respectively `\_shiftRight`) neuron fires.

In place of an explicit "tape head pointer", the head is simply whichever cluster currently has `nHead` active. There is at most one such cluster at any moment. This single-active-head invariant is specific to Turing-machine emulation, where the tape has exactly one head; systems that model full three-component attention can have several `nHead`-active clusters simultaneously — one per attention slot — without changing any of the mechanics described below.

`nIn` is the recognition direction: links from currently active cortical neurons accumulate into it, so the cluster's `nIn` lights up when its stored embedding is encountered again. `nDown` is the inverse projection: its outgoing links target exactly those cortical neurons that were active at memorization time, so firing `nDown` reactivates the stored context. The pair `(nIn, nDown)` plays the role of the `input` / `output` neurons in the higher-level cluster of \[10\], but now expressed as two ordinary neurons each with its own outgoing link list — there is no shared embedding container.

## Introducing time-aware connections

In biological neural networks, information about the sequence of embedding activations can be implicitly encoded within the set of active features itself. However, nothing prevents us from embedding such information explicitly. Doing so significantly simplifies the model.

We therefore divide connections into two types:

1. **Connections that encode feature hierarchy.** These are analogous to inter-layer connections in classical neural network models.

2. **Connections that encode temporal activation.** These are analogous to feeding the previous output of a neural network back into itself in the next computation cycle.

These two connection types represent orthogonal dimensions of computation: structural abstraction and temporal dynamics. For the simplified model considered here, we propagate temporal information for only a single previous timestep. This restriction is sufficient for the algorithms demonstrated in this work and keeps the model analytically tractable.

To achieve this without introducing an enclosing cluster structure, we represent each cortical concept by **two independent plain neurons**: `nIn` (the "current cycle" neuron) and `nPrev` (the "previous cycle" neuron). Each has its own outgoing-link container — so feature-hierarchy links live on `nIn`, and temporal-recurrence links live on `nPrev`.

The brain maintains two parallel global lists, with positional pairing:

```
class Brain {  
    // PNC is a lightweight Neuron smart pointer  
    std::vector<PNC> _nIn;    // "current cycle" neurons; carry feature-hierarchy links  
    std::vector<PNC> _nPrev;  // "previous cycle" neurons; carry temporal links  
    std::vector<PNC> _nHeads; // every cluster's nHead, i.e. the tape cells  
};
```

This separation is the key invariant of the cycle: the `nPrev` list is processed **once at the start** of each inference cycle — every active `nPrev` fires its outgoing temporal links and is then cleared, untouched for the remainder of the cycle. The `nIn` list is processed afterwards inside the virtual-layer loop (see next section), exactly as in \[10\].

Helper functions for creating links along each dimension target the appropriate half of the pair:

## Temporal discretization and virtual layers

The biological hippocampus does not record every change in cortical activity at the rate at which individual neurons fire. Instead, events are grouped, discretized in time, and stored as discrete snapshots. There is no single fixed sampling rate; rather, the effective rate is modulated and is closely tied to large-scale brain rhythms — most prominently the theta band (4–8 Hz) and, during quiet wakefulness, the alpha band (8–12 Hz). Hippocampal encoding is in fact phase-locked to theta cycles, with each cycle providing a natural temporal frame for one episodic snapshot.

The architecture proposed here adopts an analogous principle: the network is given time to settle on a recognition before the current state is committed to memory. Discretization is not driven by an external clock but by the dynamics of activation propagation itself, as described below.

A single inference cycle has two stages. First, the temporal stage fires every active `nPrev` neuron once:

```
for (Neuron& nrn : _nPrev) {  
    if (nrn.isActive())  
        nrn.send();  
}  
// _nPrev is not touched again until the end of the cycle
```

Second, the hierarchical stage propagates activation across the `nIn` list. A naive single pass would be analogous to activation propagation in a **single-layer neural network**, and such a network is highly limited in expressive power.

In our model, there is no explicit separation into physical layers. Instead, we introduce the concept of **virtual layers**. Virtual layers correspond to a dynamic topological ordering of active neurons rather than to fixed architectural layers. For this purpose, we add a boolean variable `bool \_sent` to each neuron. Before the propagation cycle, it is initialized to `false`. It acts as an execution marker, ensuring that each neuron propagates its activation at most once per cycle. We then perform activation propagation across virtual layers:

```
for (int virtualLayer = 0; !isExceptionActive(); ++virtualLayer) {  
    bool sentAny = false;  
    for (Neuron& nrn : _nIn) {  
        if (!nrn.isActive() || nrn._sent)  
            continue;  
        sentAny = true;  
        nrn.send();  
    }  
    if (!sentAny)  
        break;  
}
```

This neural network cannot enter an infinite loop: in the worst case, the number of virtual-layer iterations is bounded by the size of `nIn`, since each iteration marks at least one additional neuron as processed and no neuron is processed twice.

The maximum number of virtual layers is reached in the case of a network where all neurons are connected into a single chain. In practice, however, the number of virtual layers is typically much smaller and reflects the effective depth of the feature hierarchy. This mechanism allows the network to behave as a multi-layer system without committing to a fixed layered architecture.

Consequently, the number of virtual layers elapsed between two consecutive `memorizeCurrentState` events is not fixed: it varies from step to step depending on which neurons happen to be active. This yields an intrinsic form of *adaptive temporal discretization* — the network spends more cycles on inputs that activate deeper feature hierarchies and fewer on shallow ones, before committing the result to a hippocampal snapshot. This mirrors the biological observation that hippocampal sampling is rhythm-modulated rather than driven by a fixed clock.

## Backward deprivation

After the activation-propagation step, an additional step is performed:

```
// backward deprivation  
for (Neuron& nrn : _nIn) {  
    if (nrn.isActive())  
        nrn.sendBack();  
}
```

This step may also be called *backward deprivation*. In the original neural network — of which the present model is a simplified version — the purpose of this step at inference time is to inhibit lower-level features (in the hierarchy) by higher-level ones, performing information compression so that the hippocampus stores less redundant information. These coefficients are tunable: for some features (e.g., letters recognized as a word) the compressed representation retains all the information needed for reconstruction, while in other cases part of the information is lost during compression. Compression and decompression are not addressed in this work, but the step is nevertheless required, because the exported network depends on it for correct operation with the published weights.

Backward deprivation also plays an essential structural role in tape traversal: once propagation moves the head to a new cluster, the newly active `nHead` contributes negative back-pressure to its predecessor along the temporal `nLeft`/`nRight` → `nHead` link, pulling the previous head below threshold and deactivating it. The single-active-head invariant is therefore maintained by a generic neural mechanism rather than by special-case bookkeeping code.

## Loading sensory information

The neural network autonomously determines when sensory information (for example, input read from the console) should be loaded into sensory neurons. This is achieved via activation of a dedicated system neuron `\_askLoadSensors`.

In cases where the neural network operates without an active neural program (and therefore no activation reaches this neuron and no explicit input request is generated), or when such a program terminates, sensory input is requested automatically. This automatic request is triggered when neural activity comes to a halt - that is, when two consecutive cycles of the neural network do not change neuron activations:

```
if (_askLoadSensors->isActive() || !_activeChanged) {  
    loadSensors(); // time for new input  
}  
// at the end of the cycle: did any paired (nIn, nPrev) flip activation?  
_activeChanged = false;  
for (Neuron* nPrev : _nPrev) {  
    Neuron* nIn = inByPrev(nPrev);  
    _activeChanged |= (nIn->isActive() != nPrev->isActive());  
}
```

This approach allows the “brain” to pause for internal reasoning and then return to sensory input once a response to the current query has been produced.

## Attention Control

Attention mechanisms are commonly three-component. It may take the form of a Query–Key–Value triple in transformer-like attention mechanisms, an object–property–value triple in semantic networks, or a call–variable–value stack in function call paradigms. One compact realization of three-component attention maps all three roles onto a single hippocampal cluster: the backward temporal link carries the Query, the property (incoming-to-`nIn`) links carry the Key, and the forward temporal link carries the Value. A more general mechanism achieves the same with two clusters, allowing reflection and introspection over the attention mechanism itself. The interaction between full-fledged attention mechanisms and the hippocampus has its own subtleties and lies beyond the scope of this paper.

For the task of traversing a chessboard, however, **single-component attention** is sufficient. Here, “single-component attention” refers to a scalar persistent activation rather than a structured attention tuple.

To implement this, we use an analogue of **LSTM (Long Short-Term Memory)**: certain neurons do not lose their activation in the next computation cycle. This effect could be achieved by introducing self-links. However, for memory efficiency — given the large proportion of such neurons — it is preferable to mark them with a type tag instead.

```
class Neuron {  
    bool _isSystem = false;    // excluded from the memorized embedding (control neuron)  
    bool _isPermanent = false; // LSTM-like: keeps its activation across cycles  
};
```

Before each virtual-layer propagation pass and before loading sensory input, all neurons except those of \`\_`isPermanent\`` are reset. Such neurons preserve their activation unless explicitly deactivated.

Deactivation can occur in two ways: either other neurons send negative activation through their connections, or the neural network explicitly resets attention, as described in the following section.

## Operating modes

The first and most obvious operating mode is **memorization of information into a hippocampal cluster**.

This mode is activated either when sensory information is loaded, or when a special system neuron `\_memorizeCurrentState` becomes active. The latter allows the network to memorize internally generated activation states in the absence of external sensory input:

```
if (_askLoadSensors->isActive() || _memorizeCurrentState->isActive())  
    memorizeCurrentState();
```

Conceptually, system neurons such as `\_memorizeCurrentState` are responsible for hippocampal operation, are considered part of the hippocampal subsystem, and are **not included in the recorded embedding**. For this purpose, the network tags them as `\_isSystem = true`. System neurons participate in control flow but are explicitly excluded from episodic memory content.

The behavior of `memorizeCurrentState` depends on whether the strict Turing-machine mode is active:

```
void Brain::memorizeCurrentState() {  
    HippoCluster head = hardmaxTapeHead();  
    // remove old memories  
    head.nIn->_linksIn.deleteAllByEnd();  
    head.nDown->_linksOut.deleteAllByEnd();  
  
    // write new memories  
    for (Neuron& nrn : _nIn) {  
        if (nrn.isActive() && !nrn._isSystem) {  
            link(nrn, *head.nIn);  
            link(*head.nDown, nrn)->setActivate();  
        }  
    }  
  
    if (_strictTuringMode->isActive()) {  
        // classic Turing machine: just overwrite the current cell, no advance  
    } else {  
        // biological mode: new memory goes into its own cluster, linked to the old head  
        HippoCluster newHip = newCluster();  
        link(head, newHip);  
        *newHip.nHead = 1;  
        *head.nHead = 0;  
    }  
}
```

The second operating mode is **navigation along the memory chain**, either to the left or to the right. Unlike memorization, navigation is not driven by C++ code at all — it is handled entirely by neural propagation, as described next.

## Tape traversal as a neural operation

There is no direct hippocampal tape pointer anywhere in the system. The "tape head" is implicit — it is whichever cluster currently has `nHead` active — and shifting the head is a purely neural operation built out of the same propagation primitives that drive ordinary cortical inference.

Recall the intra-cluster wiring established by `newCluster()` (see the "Simplified hippocampus model" section): `nHead` links downstream to `nLeft`, `nRight`, and `nDown`, while `nLeft`/`nRight` are AND-gated by the global `\_shiftLeft`/`\_shiftRight` neurons. Combined with these, the inter-cluster temporal links set up at memorization time complete the picture:

```
// link(left, right) wires the rails between two adjacent clusters:  
void Brain::link(const HippoCluster& left, const HippoCluster& right) {  
    link(left.nRight, right.nPrev); // shift-right rail: fires right.nHead next cycle  
    link(right.nLeft, left.nPrev);  // shift-left  rail: fires left.nHead  next cycle  
}
```

These two `link` calls form the actual "tape rails". They live in the temporal (`nPrev`-side) link container, so they fire from the *previous-cycle* copy of `nRight`/`nLeft` into the next cluster's `nHead` on the following cycle.

Putting it together, a shift unfolds entirely through propagation. Suppose `\_shiftRight` fires in some cycle:

1. In the current cycle, `\_shiftRight` sends activation to every `nRight` neuron globally. But `nRight`'s threshold is tuned so that only the one whose local `nHead` is *also* active reaches threshold — call this cluster `H`.

2. At the end of the cycle, the activation of `H.nRight` is copied into its `nPrev` partner.

3. At the start of the next cycle, the temporal link from `H.nRight`'s `nPrev` fires into the next cluster's `nHead`. That new `nHead` activates.

4. Backward deprivation pulls the old `nHead` of `H` below threshold, so the single-active-head invariant is restored.

5. The newly active `nHead` propagates intra-cluster to its `nDown`, which fans out over its outgoing links into the cortex — re-activating exactly the cortical neurons that were active when this cell was memorized. This is the **context switch**, and it requires no special code: it is just `nHead → nDown → cortex` running through the standard virtual-layer loop.

`\_shiftLeft` is fully symmetric, using the `nLeft` neurons and the leftward temporal rails.

The model allows different policies regarding the *remaining* attention at the moment of context switch — neurons that were active prior to the switch. The context can either be cleared entirely or partially preserved by keeping `_isPermanent` neurons active. Both modes are supported by the model.

When counting characters `a` or `b`, `_isPermanent` neurons representing the corresponding counters retain their activation across context switches. In the demonstration network, the counters are optimized for ASCII output: 30 `_isPermanent` neurons store three decimal digits, while non-permanent control neurons handle counter reset, increment operations, and console output.

## Tape boundaries and strict Turing mode

Detecting that a shift has reached the edge of the tape, and (in strict mode) allocating a new blank cluster, are *not* local neural operations — they require the kind of global topology change that only the C++ runtime can perform. They are handled by a thin layer of C++ code that runs before each cycle's neural propagation:

```
// dispatched once per cycle, before the virtual-layer propagation:  
if (previouslyActive(_shiftLeft))       maybeGrowLeft();  
else if (previouslyActive(_shiftRight)) maybeGrowRight();  
else if (previouslyActive(_activateMemory)) hardmaxTapeHead().nDown->send();
```

If a boundary is reached and strict mode is off, `\_hippoLeftEnd` (or `\_hippoRightEnd`) stays active and no new rails are added — so the `nLeft`/`nRight` propagation has nowhere to go and the head stays in place. This is the default, bounded-tape mode, sufficient for the demonstrated algorithms. It is also more biologically plausible, since biological hippocampal memory is finite and content-addressed rather than positionally unbounded.

When `\_strictTuringMode` is active, the tape becomes unbounded: reaching either end dynamically allocates a new blank cluster and extends the chain, so on the *next* cycle the neural propagation has a rail to fire down and the head moves normally. The `\_strictTuringMode` flag also changes the behavior of `memorizeCurrentState`, as shown above: it overwrites the content of the current cluster instead of appending a new one — the standard Turing machine write operation, where the head modifies the cell under it without advancing the tape.

## Return as stack-restoring traversal

For the task of enumerating possible chess moves, traversal with **context reset** is more convenient than a plain shift.

For example, suppose the current board state has been memorized. Piece positions are stored in `_isPermanent` neurons as combinations of “square index – piece type” and are included in the memory record. We then move a piece, process and store the new board state, and subsequently want to return to the initial position in order to enumerate alternative moves. In this case, it is simplest to completely reset the current context and reactivate the original one.

Conceptually, this resembles returning from a function call and restoring the call stack. Accordingly, this variant of leftward traversal with context reset is called the **`return` operation**, invoked by the corresponding system neuron:

```
if (_return->isActive())  
    callReturn();
```

This mechanism effectively implements a stack-based control flow on top of the hippocampal tape. `callReturn()` shares its core mechanism with the leftward shift — the active `nHead` walks one cluster to the left, driven by the same `nLeft` rail — but it differs in two respects: (i) all non-system, non-`_isPermanent` neurons are reset before the new `nDown` fires, so the prior context vanishes cleanly; (ii) optionally, the cluster that was just left behind can be released, freeing it for reuse.

After the neural network resets the context and restores the previous one, that restored context also contains the neurons responsible for executing the traversal program. As a result, program execution continues from exactly the step at which the “stack was saved” (i.e., when `memorizeCurrentState` was invoked).

To prevent the network from looping along the same execution path, it is necessary to distinguish a function return from an initial invocation. This can be achieved by checking whether the `\_return` neuron's `nPrev` partner was active in the previous cycle. This serves as a simple branching condition distinguishing first-time execution from return paths. Other neurons can link to this condition via temporal connections (`linkTime`) and adjust execution flow accordingly.

## Results and Discussion

The source code is published in \[10\]. The demonstration neural network implements both a **simple** and a **complex** algorithm. All neuron weights and connections were created using a Domain-Specific Language on top of C++ rather than learned via gradient-based training.

The *simple algorithm* memorizes the input sequence. Upon receiving a query such as `count a` or `count b`, the network traverses the stored memory backward, counts occurrences of the specified symbol using an internal counter, outputs the result in decimal form, and returns the tape head to its original position. Only counting of the tokens `a` and `b` is supported; extending the counting algorithm to arbitrary tokens would require a full attention mechanism, which is beyond the scope of this paper.

The *complex algorithm* interprets inputs such as `e2 e4` as chess move notation. Based on the sequence of moves, the network constructs the current state of a chessboard. Optionally, it outputs the current board state as ASCII graphics. Upon request, the network enumerates all possible legal chess moves for either White or Black pieces, depending on whose turn it is according to the move notation. En passant and castling are supported. Rollback on an impossible or illegal move is not supported. Existing neural chess engines such as **Leela Chess Zero** use neural networks only to evaluate a *single* chess position; the generation of legal moves is still performed by conventional C++ code. This work represents a step toward transferring that logic into the neural network itself. In the intended hybrid system, check detection is delegated to Lc0: after each candidate move is generated by the neural network, the Lc0 value network evaluates the resulting position, implicitly filtering out moves that leave the king in check.

The network at initialization contains 20004 neurons (cortical, sensory, effector, and hippocampal taken together), of which 9998 are recurrent (the `nPrev` "previous cycle" neurons), and 40630 links. Input is tokenized by whitespace into individual words. At startup, the network requests sensor neurons for all chess square tokens in both lower- and upper-case (`a1`–`h8` and `A1`–`H8`), as well as the command tokens `count`, `a`, `b`, `print`, `noprint`, and `enumerate`, yielding 134 sensor neurons in total. An additional 33 effector neurons are allocated for ASCII board rendering. The remaining neurons encode program state and execution logic. The network is constructed deterministically, so the reported neuron/link counts, cycle numbers, and textual output are independent of the build environment; this was verified on two toolchains that produced identical results — Windows (MSVC, Visual Studio 2022, CMake 4.3.2) and macOS (clang 16.0, CMake 3.31). Full sources and build instructions are archived at \[10\]. A sample session:

```
>noprint  
>e2 e4  
>a7 a6  
>a2 a4  
>print  
  
 |ABCDEFGH  
8|rnbqkbnr  
7|.ppppppp  
6|p.......  
5|........  
4|P...P...  
3|........  
2|.PPP.PPP  
1|RNBQKBNR
```

The `enumerate` command traverses all possible moves for the current player and, when `print` mode is active, outputs the resulting board for each variant.

**Performance.** The number of cycles required to enumerate a single board depends strongly on the number of pieces and their placement. If by "cycle" we mean one `for`-loop pass over the neurons of a single layer, then a full chessboard enumeration right after a game has just started takes **6856 cycles**. For example, for a single Pawn it takes **236 cycles**, which cover: the `+1` and `+2` steps forward, captures on the left and right diagonals (4 moves total), the returns from those positions, the calls to emit the final move, and the no-ops to wait for activations to settle — all of that multiplied by several virtual layers (3 at least, up to 10), recurrent neurons, and backward-deprivation steps (2 cycles). So if we divide `236 / 4 / (2 + 3..10)`, we get roughly 5–11 instructions per "function call", where a "function call" is a sequence that changes the cell coordinates, updates the chessboard, analyzes the final result, emits a valid move, and performs the no-ops needed to settle and return from the call.

**Validity estimation.** Estimating the percentage of valid moves is complicated by the fact that chess admits a very large number of legal moves. For a realistic estimate, the game collection `lichess\_db\_standard\_rated\_2025-05.pgn` was downloaded. Each game was then analyzed with the **Stockfish** chess engine, and for every move a metric was computed: whether that move could potentially introduce an error. An error could arise if moving at least one of one's own pieces could expose one's own king to check (since the engine does not yet perform such a check). Across 700 thousand games, roughly **7.9%** of boards were potentially dangerous in this sense. At the same time, this is an upper bound, because such a potentially dangerous board still contains many moves that the neural network will produce correctly. More precise validity estimates are possible, but it is a higher priority to direct effort toward fixing the engine itself.

## Future Work

The following directions are planned for subsequent work:

- **Full attention with the hippocampus.** Integrating a three-component attention mechanism into the hippocampal model to support retrieval over arbitrary token vocabularies.

- **Inhibition and compression.** Suppression of low-level features by higher-level abstractions, and data compression during the memorization step.

- **Learning new features.** Sketching algorithms for constructing new high-level neuronal assemblies via machine learning, enabling the network to extend its own feature hierarchy.

- **Emotional self-evaluation.** Introducing reward-like signals for the network's own actions; the planned completion of the neural chess engine will serve as a concrete testbed for this mechanism.

## Conclusion

We have presented an explicitly-linked neural network augmented with a hippocampus-inspired internal memory model. Unlike prior work, where memory resides outside the network, the proposed architecture stores each memory record as a small cluster of neurons within the network substrate itself, and even the tape head is represented by neuronal activation rather than an external pointer — so tape shifts become ordinary neural propagation through fixed intra- and inter-cluster wiring. The legal-move enumeration result also closes one of the standing subproblems on the path to a fully neural chess engine: in existing systems such as Leela Chess Zero, move generation remains in conventional code, and our demonstration shows it can be moved into the neural substrate itself.

Beyond Turing-machine emulation, this hippocampus model generalizes the tape into a more universal structure — one capable of storing several values per cell simultaneously. Because each operating mode is realized by a few dedicated neurons inside the cluster (`nLeft`/`nRight` for shifts, `nDown` for context re-projection, and so on), the model's behavioral repertoire can be extended comparatively cheaply: a new mode is added by introducing additional specialized neurons into the cluster and wiring them with the same fixed intra-cluster pattern, without altering the underlying neuron type or the propagation rule. It also takes a step toward full three-component attention. Furthermore, having full control over tape shifts and over the flow of activations into and out of the tape, the network itself can govern the dispatch of training batches according to the importance of the stored memories.

The architecture offers four practical advantages over external-memory approaches: (i) memory content is directly accessible to learning rules, enabling future on-line weight adaptation; (ii) the hippocampal chain naturally implements stack-based control flow via the `return` operation; (iii) the model is analytically tractable — termination is guaranteed by the virtual-layer propagation scheme; (iv) memorization is intrinsically rhythm-like — the variable virtual-layer count between consecutive memorize events provides adaptive temporal discretization without an external clock.

## Acknowledgments

AI-assisted tools (Claude Code with Claude Opus models, Anthropic) were used to draft and polish the English manuscript, and to help structure exposition under author direction. All scientific decisions — including the model design, the choice of demonstration tasks, and the conclusions — are the author's own.

**References**

1. Graves et al. (2014) – Neural Turing Machines. Introduces a neural network controller with an external memory tape accessed by attentional read/write heads. [https://arxiv.org/pdf/1410.5401](https://arxiv.org/pdf/1410.5401)

2. Graves et al. (2016) – Hybrid computing using a neural network with dynamic external memory (Differentiable Neural Computer). Extends the NTM with a larger external memory and more sophisticated read/write mechanisms (published in Nature). [https://web.stanford.edu/class/psych209/Readings/GravesWayne16DNC.pdf](https://web.stanford.edu/class/psych209/Readings/GravesWayne16DNC.pdf)

3. Weston et al. (2015) – Memory Networks. Proposes combining neural inference with a long-term external memory module for QA tasks (ICLR 2015). [https://arxiv.org/pdf/1410.3916](https://arxiv.org/pdf/1410.3916)

4. Joulin & Mikolov (2015) – Inferring Algorithmic Patterns with Stack-Augmented RNNs. Uses an RNN augmented with a differentiable external stack (push/pop operations) to learn simple algorithms (NeurIPS 2015). [https://arxiv.org/pdf/1503.01007](https://arxiv.org/pdf/1503.01007)

5. Grefenstette et al. (2015) – Learning to Transduce with Unbounded Memory. Introduces RNNs with differentiable stack, queue, and deque structures as external memory, improving generalization on formal language tasks (NeurIPS 2015). [https://arxiv.org/abs/1506.02516](https://arxiv.org/abs/1506.02516)

6. Kurach et al. (2016) – Neural Random-Access Machines. Investigates a neural model that manipulates pointers to an external random-access memory (tape) for algorithmic tasks (ICLR 2016). [https://arxiv.org/abs/1511.06392](https://arxiv.org/abs/1511.06392)

7. Mali et al. (2020) – Recognizing Long Grammatical Sequences Using Recurrent Networks Augmented With An External Differentiable Stack. Augments RNNs with an external differentiable stack to improve recognition of context-free languages, achieving generalization on sequences up to length 160. [https://arxiv.org/pdf/2004.07623](https://arxiv.org/pdf/2004.07623)

8. Siegelmann & Sontag (1995) – On the Computational Power of Neural Nets. Theoretical result proving that a properly structured analog RNN can simulate a Universal Turing Machine (tape effectively encoded in the network's real-valued activations). https://binds.cs.umass.edu/papers/1995\_Siegelmann\_JComSysSci.pdf

9. Chung & Siegelmann (2021) – Turing Completeness of Bounded-Precision RNNs with Dynamic Memory. Demonstrates a growing-memory RNN that integrates the Turing machine tape as a stack of neurons inside the network (NeurIPS 2021). [https://proceedings.neurips.cc/paper\_files/paper/2021/file/ef452c63f81d0105dd4486f775adec81-Paper.pdf](https://proceedings.neurips.cc/paper_files/paper/2021/file/ef452c63f81d0105dd4486f775adec81-Paper.pdf)

10. Kozachuk (2026) - source code for this article with hippocampus model. Zenodo. [https://doi.org/10.5281/zenodo.20606465](https://doi.org/10.5281/zenodo.20606465). Repository: [https://github.com/neurocod/neuronal-Turing-machine](https://github.com/neurocod/neuronal-Turing-machine)

