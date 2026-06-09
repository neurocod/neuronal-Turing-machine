//SemanticNN.h
#pragma once
#include "Neuron.h"
#include <iostream>
#include <map>
#include <string>

class SemanticNN {
public:
	SemanticNN(std::initializer_list<char> types,
		std::initializer_list<float> thresholds,
		std::initializer_list<char> isSystem,
		std::initializer_list<char> isPermanent,
		std::initializer_list<LinkInitializer> links
	);
	virtual ~SemanticNN();
	Neuron* newNeuron(Neuron::Type type);
	Neuron* byId(bioId id)const;
	bool removeNeuron(Neuron* nc);

	Link* link(Neuron& from, Neuron& to);
	Link* link(Neuron* from, Neuron* to) { return link(*from, *to); }

	void writeActivationsToFile() const;
	// Returns a human-readable summary of the network size: neuron and link counts.
	virtual std::string printStat() const;
	// Assigns the debug-only Neuron::_comment fields from a newline-separated file
	// (one comment per neuron, in id order). Best-effort: a missing file or a line
	// count that differs from the neuron count is silently tolerated.
	void loadCommentsFromFile(const std::string& filepath);
	virtual void loadSensors() = 0; // input -> neurons
	virtual void pushEffectors() = 0; // neurons -> std::cout
	virtual std::vector<Neuron*> outputEmbedding()const { return {}; }
protected:
	bioId _nextFreeId = 0;
	Vector<Neuron*> _neurons;
	uint64_t _tokensRead = 0;
	uint64_t _cycle = 0; // total
	uint64_t _cycleForCurrentToken = 0; // becomes 0 at each new token
	bool _needExit = false;
};