// HippoBrain.cpp : Defines the entry point for the application.
#include "HippoBrain.h"
#include <sstream>

using Brain = HippoBrain;

std::string HippoBrain::printStat() const {
	std::ostringstream oss;
	oss << SemanticNN::printStat();
	oss << "hippocampus clusters: " << _nHeads.size()
		<< ", recurrent neurons: " << _nPrev.size() << '\n';
	return oss.str();
}

HippoBrain::HippoBrain(std::initializer_list<char> types,
	std::initializer_list<float> thresholds,
	std::initializer_list<char> isSystem,
	std::initializer_list<char> isPermanent,
	std::initializer_list<char> isRecurrent,
	std::initializer_list<LinkInitializer> links):
	SemanticNN(types, thresholds, isSystem, isPermanent, links)
{
	// fill lists for optimized iterations
	assert(isRecurrent.size() == _neurons.size());
	auto itRecurrent = isRecurrent.begin();
	for (Neuron* nrn : _neurons) {
		if (*itRecurrent)
			_nPrev.push_back(nrn);
		else
			_nIn.push_back(nrn);
		
		if (nrn->_type == Neuron::TypeHippo && nrn->_isPermanent)
			_nHeads.push_back(nrn);
		
		++itRecurrent;
	}
}
void Brain::inferenceCycle() {
	while (!_needExit)
		inferenceStep();
}
void Brain::cycleUntillEnough() { // used in Unit Testing
	do {
		inferenceStep();
	} while (_activeChanged && !_needExit);
}
PNC Brain::prevByIn(PNC current)const {
	// this is a contract that these neurons are created in pairs
	PNC ret = byId(current->_id - 1);
	assert(ret);
	return ret;
}
PNC Brain::inByPrev(PNC prev)const {
	// this is a contract that these neurons are created in pairs
	PNC ret = byId(prev->_id + 1);
	assert(ret);
	return ret;
}
bool Brain::previouslyActive(PNC cur)const {
	if (Neuron* nrn = prevByIn(cur))
		return nrn->isActive();
	return false;
}
struct Brain::HippoCluster {
	Neuron* nIn = 0;
	Neuron* nPrev = 0;
	Neuron* nHead = 0;
	Neuron* nDown = 0;
	Neuron* nLeft = 0;
	Neuron* nRight = 0;
	void fillBy(Brain& brain, Neuron* nHead) {
		*this = HippoCluster();
		if (!nHead)
			return;
		const bioId id = nHead->_id;
		// offsets as in Brain::newCluster
		nPrev = brain.byId(id - 2);
		nIn = brain.byId(id - 1);
		this->nHead = nHead;
		nDown = brain.byId(id + 1);
		nLeft = brain.byId(id + 2);
		nRight = brain.byId(id + 3);
		if (!nIn
			|| !nPrev
			|| !nHead
			|| !nDown
			|| !nLeft
			|| !nRight)
		{
			*this = HippoCluster();
		}
	}
	void print(const char* prefix = nullptr) const {
		if (prefix)
			std::cout << prefix << "\n";
		for (Neuron* nrn : {nIn, nPrev, nHead, nDown, nLeft, nRight})
			if (nrn)
				nrn->print();
	}
};
Neuron* Brain::newNeuron(Neuron::Type type, bool isPrev) {
	Neuron* ret = SemanticNN::newNeuron(type);
	if (isPrev)
		_nPrev.push_back(ret);
	else
		_nIn.push_back(ret);
	return ret;
}
Brain::HippoCluster Brain::newCluster() {
	HippoCluster nc;
	nc.nPrev = newNeuron(Neuron::TypeHippo, true);
	nc.nIn = newNeuron(Neuron::TypeHippo);
	
	nc.nHead = newNeuron(Neuron::TypeHippo);
	nc.nHead->_isPermanent = true;
	_nHeads.push_back(nc.nHead);
	nc.nDown = newNeuron(Neuron::TypeHippo);
	nc.nLeft = newNeuron(Neuron::TypeHippo);
	nc.nRight = newNeuron(Neuron::TypeHippo);

	nc.nHead->_isSystem = true;
	nc.nLeft->_isSystem = true;
	nc.nRight->_isSystem = true;
	nc.nDown->_isSystem = true;

	nc.nHead->_comment = "nHead";
	nc.nLeft->_comment = "nLeft";
	nc.nRight->_comment = "nRight";
	nc.nDown->_comment = "nDown";

	link(nc.nHead, nc.nDown);
	link(nc.nHead, nc.nLeft);
	link(nc.nHead, nc.nRight);
	link(nc.nIn, nc.nHead);
	linkAnd(_shiftLeft, nc.nLeft);
	linkAnd(_shiftRight, nc.nRight);
	linkAnd(_activateMemory, nc.nDown);
	link(nc.nPrev, nc.nHead)->b = 1.1f; // so hardmax chooses it
	return nc;
}
Brain::HippoCluster Brain::hardmaxTapeHead() {
	// find max
	Neuron* max = 0;
	for (Neuron* nrn: _nHeads) {
		if (!max || nrn->act > max->act)
			max = nrn;
	}
	
	// deprivate others
	for (Neuron* nrn : _nHeads) {
		*nrn = 0;
	}
	
	HippoCluster ret;
	if (max) {
		*max = 1; // activate single cell
		ret.fillBy(*this, max);
	}
	return ret;
}

void Brain::inferenceStep() {
	if (_return->isActive()) {
		callReturn();
	} else {
		// swap cur/next cycle activation for `were active at prev cycle` neurons
		for (Neuron& nrn : _nPrev) {
			nrn._sent = false;
			nrn = 0;
			for (const Link* link : nrn._linksIn) {
				const Neuron& nIn = link->_source;
				if (nIn.isActive()) {
					nrn = 1;
					break;
				}
			}
		}
		++_cycle; // performance counter after each cycle
		// and the rest of neurons
		for (Neuron& nrn : _nIn) {
			nrn._sent = false;
			if (nrn._isPermanent) {
				if (!nrn.isActive())
					nrn = 0;
			} else {
				nrn = 0;
			}
			nrn.clipToThreshold();
		}
		++_cycle;
	}
	++_cycleForCurrentToken;

	// time link directions
	for (Neuron& nrn : _nPrev) {
		if (nrn.isActive())
			nrn.send();
	}
	++_cycle;

	if (previouslyActive(_shiftLeft)) {
		maybeGrowLeft();
	} else if (previouslyActive(_shiftRight)) {
		maybeGrowRight();
	} else if (previouslyActive(_activateMemory)) {
		hardmaxTapeHead().nDown->send();
	} else if (_askLoadSensors->isActive() || !_activeChanged) {
		loadSensors(); // time for new input
	}

	for (int virtualLayer = 0; !isExceptionActive(); ++virtualLayer) {
		++_cycle;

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
	// backward deprivation
	for (Neuron& nrn : _nIn) {
		if (nrn.isActive())
			nrn.sendBack();
	}
	++_cycle;

	if (!isExceptionActive()) {
		if (_askLoadSensors->isActive() || _memorizeCurrentState->isActive())
			memorizeCurrentState();

		pushEffectors();
	}
	_activeChanged = false;
	for(Neuron* nPrev: _nPrev) {
		Neuron* nIn = inByPrev(nPrev);
		const bool act = nIn->isActive();
		_activeChanged |= (act != nPrev->isActive());
	}
	if (!_activeChanged && chainOfThoughtsMode())
		_return->activate();
}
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
	head.nIn->thr = head.nIn->_linksIn.size() + 1;

	if (_strictTuringMode->isActive()) {
		// in classic Turing machine, we only override current cell value without advance
	} else {
		// in more biological implementation, new memory goes into it's own compartment, and we link it with older
		HippoCluster newHip = newCluster();
		link(head, newHip);
		*newHip.nHead = 1;
		*head.nHead = 0;
	}
}
void Brain::link(const HippoCluster& left, const HippoCluster& right) {
	link(left.nRight, right.nPrev); // nPrev so it will activate next cycle
	link(right.nLeft, left.nPrev); // nPrev so it will activate next cycle
}
Link* Brain::linkAnd(Neuron& property, Neuron& sum) {
	Link* ret = link(property, sum);
	sum.thr += 1;
	return ret;
}
void Brain::callReturn() {
	assert(chainOfThoughtsMode());
	_activeChanged = true;
	auto head = hardmaxTapeHead();
	for (Neuron* nrn : _neurons) { // deactivate permanent+other neurons
		*nrn = 0;
		nrn->_sent = false;
	}
	// We may use activation, not a direct call, but this saves 1 network cycle
	auto next = prevCluster(head);
	if (!next.nHead) { // end reached
		_askLoadSensors->activate();
		return;
	}
	*head.nHead = 0;
	next.nHead->activate();
	next.nDown->send();
	// mark `branching condition was` met after network was reset
	prevByIn(_return)->activate();
}

Neuron* Brain::headByPrev(Neuron* nPrev)const {
	// inter-cluster links target the neighbour's nPrev (see Brain::link(HippoCluster,HippoCluster));
	// nHead sits two ids after nPrev (see Brain::newCluster / HippoCluster::fillBy offsets)
	return nPrev ? byId(nPrev->_id + 2) : 0;
}
Brain::HippoCluster Brain::prevCluster(const HippoCluster& cur) {
	HippoCluster ret;
	for (Link* link : cur.nLeft->_linksOut) {
		ret.fillBy(*this, headByPrev(&link->_target));
		break;
	}
	return ret;
}
Brain::HippoCluster Brain::nextCluster(const HippoCluster& cur) {
	HippoCluster ret;
	for (Link* link : cur.nRight->_linksOut) {
		ret.fillBy(*this, headByPrev(&link->_target));
		break;
	}
	return ret;
}
void Brain::maybeGrowLeft() {
	HippoCluster head = hardmaxTapeHead();
	HippoCluster left = prevCluster(head);
	if (!left.nHead) {
		_hippoLeftEnd->activate();
		const bool useInfiniteTape = _strictTuringMode->isActive();
		if (useInfiniteTape) {
			left = newCluster();
			link(left, head);
		} else {
			return;
		}
	}
	_activateMemory->activate();
}

void Brain::maybeGrowRight() {
	HippoCluster head = hardmaxTapeHead();
	HippoCluster right = nextCluster(head);
	if (!right.nHead) {
		_hippoRightEnd->activate();
		const bool useInfiniteTape = _strictTuringMode->isActive();
		if (useInfiniteTape) {
			right = newCluster();
			link(head, right);
		} else {
			return;
		}
	}
	_activateMemory->activate();
}