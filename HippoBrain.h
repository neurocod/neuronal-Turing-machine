// HippoBrain.h
#pragma once
#include "SemanticNN.h"

class HippoBrain: public SemanticNN {
public:
	HippoBrain(std::initializer_list<char> types,
		std::initializer_list<float> thresholds,
		std::initializer_list<char> isSystem,
		std::initializer_list<char> isPermanent,
		std::initializer_list<char> isRecurrent,
		std::initializer_list<LinkInitializer> links
	);
	void inferenceCycle();
	void inferenceStep();
	void cycleUntillEnough();
	std::string printStat() const override;
protected:
	bool _activeChanged = true;
	PNC _askLoadSensors;
	PNC _return; // step hippocampus back + reset context to that step
	PNC _hippo; // current pointer to the active cluster that reveices memories or recalls them
	PNC _activateMemory; // recall memories from hippo
	PNC _strictTuringMode; // active -> makes infinite memory tape, and memorizeCurrentState only writes 1 cell without advance
	PNC _shiftLeft;
	PNC _shiftRight;
	PNC _hippoLeftEnd;
	PNC _hippoRightEnd;
	PNC _memorizeCurrentState;
	Vector<PNC> _nIn; // general type
	Vector<PNC> _nPrev; // recurrent - paired neuron was active during previous cycle
	Vector<PNC> _nHeads; // hippocampus tape cells
	PNC prevByIn(PNC current)const;
	PNC inByPrev(PNC next)const;
	Neuron* headByPrev(Neuron* nPrev)const;
	bool previouslyActive(PNC cur)const;

	bool isExceptionActive() const { return _return->isActive(); }
	bool chainOfThoughtsMode() const { return !_askLoadSensors->isActive(); }
	void maybeGrowLeft();
	void maybeGrowRight();
	void callReturn();
	void memorizeCurrentState();

	struct HippoCluster;
	// choose active tape head using hardmax operation and return it
	HippoCluster hardmaxTapeHead();
	HippoCluster newCluster();
	HippoCluster prevCluster(const HippoCluster& cur);
	HippoCluster nextCluster(const HippoCluster& cur);
	Neuron* newNeuron(Neuron::Type type, bool isPrev = false);
	using SemanticNN::link;
	void link(const HippoCluster& left, const HippoCluster& right);
	Link* linkAnd(Neuron& property, Neuron& sum);
	Link* linkAnd(Neuron* property, Neuron* sum) { return linkAnd(*property, *sum); }
};