#pragma once
#include "Link.h"
#include <string>

class SemanticNN;

class Neuron {
public:
	float act = 0; // activation
	float thr = 1; // threshold
	bool isActive() const { return act >= thr; }
	void activate() { act = thr; }
	void clipToThreshold() { if (act > thr) act = thr; }
	void operator+=(float f) { act += f; }
	void operator=(float f) { act = f; }

	LinksI _linksIn;
	LinksO _linksOut;

	enum Type { // Debug info to validate exported network
		TypeSensor,
		TypePermanent,
		TypeTemp,
		TypeCmd,
		TypeHippo,
		TypeEffector,

		TypeLast
	};
	const bioId _id;
	const Neuron::Type _type;
	SemanticNN& _brain;
	Neuron(Neuron::Type type, bioId id, SemanticNN& brain);
	~Neuron();
	Neuron* prevNC()const;
	Neuron* lastNextNC()const;
	void send(); // mark as sent and propagate activation along _linksOut
	void sendBack(); // backward deprivation: feed link->back * source.thr to each _linksIn source
	void print() const; // dump all fields to std::cout for debugging

	bool _sent = false; // optimization
	bool _isSystem = false; // prevents memorizing by hippocampus if true
	bool _isPermanent = false; // saves activation between cycle
	std::string _comment; // debug-only to check export
};

// Lightweight smart pointer to Neuron, adds ability to write `for (Neuron& nrn: someList)`
class PNC {
protected:
	Neuron* p = 0;
public:
	PNC() {}
	PNC(nullptr_t) {}
	PNC(int null) {
		assert(0 == null);
	}
	PNC(const PNC& other) : p(other.p) {}
	PNC(const PNC* other) : p(other ? other->p : 0) {}
	PNC(Neuron* cluster) : p(cluster) {}
	PNC(Neuron& cluster) : p(&cluster) {}
	Neuron* operator=(Neuron& nc) {
		p = &nc;
		return p;
	}
	Neuron* operator->()const { return p; }
	operator Neuron* ()const { return p; }
	operator Neuron& ()const { return *p; }
	bool operator!=(const PNC& other)const { return p != other.p; }
	bool operator!=(const Neuron* other)const { return p != other; }
	bool operator!=(const Neuron& other)const { return p != &other; }

	bool operator!=(PNC& other)const { return p != other.p; }
	bool operator!=(Neuron* other)const { return p != other; }
	bool operator!=(Neuron& other)const { return p != &other; }
	
	bool operator==(const PNC& other)const { return p == other.p; }
	bool operator==(const Neuron& other)const { return p == &other; }
	bool operator==(const Neuron* other)const { return p == other; }
	bool operator==(bioId id)const {
		if (p)
			return p->_id == id;
		return id == 0;
	}
	bool operator==(PNC& other)const { return p == other.p; }
	bool operator==(Neuron& other)const { return p == &other; }
	bool operator==(Neuron* other)const { return p == other; }
};