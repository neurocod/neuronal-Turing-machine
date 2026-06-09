//SemanticNN.cpp
#include "SemanticNN.h"
#include <filesystem>
#include <fstream>
#include <sstream>
using namespace std;

SemanticNN::SemanticNN(std::initializer_list<char> types,
	std::initializer_list<float> thresholds,
	std::initializer_list<char> isSystem,
	std::initializer_list<char> isPermanent,
	std::initializer_list<LinkInitializer> links)
{
	assert(types.size() == thresholds.size());
	assert(types.size() == isSystem.size());
	assert(types.size() == isPermanent.size());
	auto itThr = thresholds.begin();
	auto itSystem = isSystem.begin();
	auto itPerm = isPermanent.begin();
	for (char type : types) {
		Neuron* nrn = newNeuron((Neuron::Type)type);
		nrn->thr = *itThr;
		nrn->_isSystem = (*itSystem) != 0;
		nrn->_isPermanent = (*itPerm) != 0;
		++itThr;
		++itSystem;
		++itPerm;
	}
	for (auto&& init : links) {
		Neuron* from = byId(init.from);
		Neuron* to = byId(init.to);
		assert(from && to);
		Link* pl = link(*from, *to);
		pl->b = init.b;
		pl->back = init.back;
	}
}
SemanticNN::~SemanticNN() {
	_neurons.deleteAllByEnd();
}
Neuron* SemanticNN::newNeuron(Neuron::Type type) {
	// production should use optimized version like intrusive containers (instead of operator new)
	Neuron* ret = new Neuron(type, _nextFreeId++, *this);
	_neurons.push_back(ret);

	return ret;
}
bool SemanticNN::removeNeuron(Neuron* nc) {
	if (!nc)
		return false;
	assert(this == &nc->_brain && !_neurons.empty());

	// Fast path: last element
	if (_neurons.back() == nc) {
		_neurons.pop_back();
		return true;
	}

	// Binary search
	auto it = std::lower_bound(_neurons.begin(), _neurons.end(), nc->_id,
		[](Neuron* a, bioId v) { return a->_id < v; });

	if (it != _neurons.end() && (*it)->_id == nc->_id) {
		assert(*it == nc);
		_neurons.erase(it);
		return true;
	}

	assert(false);
	// Fallback: linear search (should be uncommon)
	auto found = std::find(_neurons.begin(), _neurons.end(), nc);
	if (found == _neurons.end())
		return false;
	_neurons.erase(found);
	return true;
}

Neuron* SemanticNN::byId(bioId id)const {
	if (id >= _nextFreeId || _neurons.empty())
		return nullptr;
	// optimization for when id's go as contiguous block of ids
	if (id < _neurons.size() && _neurons[id]->_id == id)
		return _neurons[id];
	// binary search on already sorted _neurons to find cluster with proper _id
	auto it = std::lower_bound(_neurons.begin(), _neurons.end(), id,
		[](Neuron* a, bioId v) { return a->_id < v; });
	if (it != _neurons.end() && (*it)->_id == id)
		return *it;
	return 0;
}
Link* SemanticNN::link(Neuron& from, Neuron& to) {
	return new Link(from, to);
}
void SemanticNN::loadCommentsFromFile(const std::string& filepath) {
	// _comment is debug-only, so this is intentionally forgiving: if the file is
	// absent or out of sync we just leave the remaining comments empty.
	std::ifstream ifs(filepath, std::ios::binary);
	if (!ifs)
		return;
	std::string line;
	for (bioId id = 0; id < _neurons.size() && std::getline(ifs, line); ++id) {
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		// Reverse the escaping done on export (backslash, \r, \n).
		std::string unescaped;
		unescaped.reserve(line.size());
		for (size_t i = 0; i < line.size(); ++i) {
			if (line[i] == '\\' && i + 1 < line.size()) {
				switch (line[++i]) {
					case 'n': unescaped += '\n'; break;
					case 'r': unescaped += '\r'; break;
					case '\\': unescaped += '\\'; break;
					default: unescaped += '\\'; unescaped += line[i]; break;
				}
			} else {
				unescaped += line[i];
			}
		}
		if (Neuron* nc = byId(id))
			nc->_comment = std::move(unescaped);
	}
}
std::string SemanticNN::printStat() const {
	// Each link is stored once in its source's _linksOut, so summing those sizes
	// counts every link exactly once.
	size_t links = 0;
	for (Neuron* nc : _neurons)
		links += nc->_linksOut.size();

	std::ostringstream oss;
	oss << "neurons: " << _neurons.size() << ", links: " << links << '\n';
	return oss.str();
}
void SemanticNN::writeActivationsToFile()const {
	const std::string filepath = R"(c:\g\temp\neurons.bin)";

	// Ensure output directory exists (no-op if parent path is empty)
	std::filesystem::path p(filepath);
	if (!p.parent_path().empty()) {
		std::error_code ec;
		std::filesystem::create_directories(p.parent_path(), ec);
		// ignore errors; we'll detect failure when opening the file
	}

	std::ofstream ofs(filepath, std::ios::binary);
	if (!ofs) {
		std::cerr << "Failed to open file for writing: " << filepath << '\n';
		return;
	}

	// Write number of neurons as uint32_t
	uint32_t count = static_cast<uint32_t>(_neurons.size());
	ofs.write(reinterpret_cast<const char*>(&count), sizeof(count));

	// Dump every neuron field from Neuron.h except links (_linksIn/_linksOut),
	// so the reverse export can validate the network was assembled correctly.
	for (Neuron* nc : _neurons) {
		uint32_t id = nc->_id;
		char type = static_cast<char>(nc->_type);
		float act = nc->act;
		float thr = nc->thr;
		char sent = nc->_sent;
		char isSystem = nc->_isSystem;
		char isPermanent = nc->_isPermanent;
		ofs.write(reinterpret_cast<const char*>(&id), sizeof(id));
		ofs.write(&type, sizeof(type));
		ofs.write(reinterpret_cast<const char*>(&act), sizeof(act));
		ofs.write(reinterpret_cast<const char*>(&thr), sizeof(thr));
		ofs.write(&sent, sizeof(sent));
		ofs.write(&isSystem, sizeof(isSystem));
		ofs.write(&isPermanent, sizeof(isPermanent));
		// _comment: uint32 length followed by the raw (UTF-8) bytes.
		uint32_t commentLen = static_cast<uint32_t>(nc->_comment.size());
		ofs.write(reinterpret_cast<const char*>(&commentLen), sizeof(commentLen));
		ofs.write(nc->_comment.data(), commentLen);
	}

	ofs.close();
}