package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"strings"
	"time"

	"github.com/hyperledger/fabric-contract-api-go/contractapi"
)

type SmartContract struct {
	contractapi.Contract
}

type Hospital struct {
	DocType      string `json:"docType"`
	HospitalID   string `json:"hospitalId"`
	Name         string `json:"name"`
	MSPID        string `json:"mspId"`
	RegisteredBy string `json:"registeredBy"`
	TxID         string `json:"txId"`
	Timestamp    string `json:"timestamp"`
}

type TrainingRound struct {
	DocType      string   `json:"docType"`
	RoundID      string   `json:"roundId"`
	Participants []string `json:"participants"`
	Epsilon      float64  `json:"epsilon"`
	Delta        float64  `json:"delta"`
	Mechanism    string   `json:"mechanism"`
	Status       string   `json:"status"`
	SubmittedBy  string   `json:"submittedBy"`
	TxID         string   `json:"txId"`
	Timestamp    string   `json:"timestamp"`
}

type Model struct {
	DocType      string  `json:"docType"`
	ModelID      string  `json:"modelId"`
	Version      string  `json:"version"`
	ArtifactHash string  `json:"artifactHash"`
	RoundID      string  `json:"roundId"`
	Epsilon      float64 `json:"epsilon"`
	Delta        float64 `json:"delta"`
	SubmittedBy  string  `json:"submittedBy"`
	TxID         string  `json:"txId"`
	Timestamp    string  `json:"timestamp"`
}

type HistoryEntry struct {
	TxID      string `json:"txId"`
	Timestamp string `json:"timestamp"`
	IsDelete  bool   `json:"isDelete"`
	Value     string `json:"value,omitempty"`
}

func transactionMetadata(ctx contractapi.TransactionContextInterface) (string, string, error) {
	txID := ctx.GetStub().GetTxID()
	ts, err := ctx.GetStub().GetTxTimestamp()
	if err != nil {
		return "", "", err
	}
	return txID, ts.AsTime().UTC().Format(time.RFC3339Nano), nil
}

func callerMSP(ctx contractapi.TransactionContextInterface) (string, error) {
	return ctx.GetClientIdentity().GetMSPID()
}

func isOrganizationAdmin(ctx contractapi.TransactionContextInterface) (bool, error) {
	cert, err := ctx.GetClientIdentity().GetX509Certificate()
	if err != nil {
		return false, err
	}
	for _, ou := range cert.Subject.OrganizationalUnit {
		if strings.EqualFold(ou, "admin") {
			return true, nil
		}
	}
	return false, nil
}

func requireRegisteredHospital(ctx contractapi.TransactionContextInterface) (string, error) {
	msp, err := callerMSP(ctx)
	if err != nil {
		return "", err
	}
	if strings.TrimSpace(msp) == "" {
		return "", fmt.Errorf("caller MSP ID cannot be empty")
	}
	if err := validateRegisteredHospitalRecord(ctx, msp); err != nil {
		return "", err
	}
	return msp, nil
}

func validateHash(hash string) bool {
	if len(hash) != 64 {
		return false
	}
	_, err := hex.DecodeString(hash)
	return err == nil
}

// RegisterHospital is retained for API compatibility.
// New hospitals must use the membership approval workflow.
func (s *SmartContract) RegisterHospital(
	ctx contractapi.TransactionContextInterface,
	hospitalID string,
	name string,
) error {
	return fmt.Errorf(
		"direct hospital registration is disabled; use RequestMembership and the approval workflow",
	)
}

// CreateTrainingRound records privacy and federated-round audit metadata.
// It does not store patient data, model weights, or local training records.
func (s *SmartContract) CreateTrainingRound(
	ctx contractapi.TransactionContextInterface,
	roundID string,
	participantsJSON string,
	epsilon float64,
	delta float64,
	mechanism string,
) error {
	msp, err := requireRegisteredHospital(ctx)
	if err != nil {
		return err
	}
	if strings.TrimSpace(roundID) == "" {
		return fmt.Errorf("round ID cannot be empty")
	}
	if math.IsNaN(epsilon) || math.IsInf(epsilon, 0) || epsilon <= 0 {
		return fmt.Errorf("epsilon must be finite and greater than zero")
	}
	if math.IsNaN(delta) || math.IsInf(delta, 0) || delta <= 0 || delta >= 1 {
		return fmt.Errorf("delta must be finite and between zero and one")
	}
	if strings.TrimSpace(mechanism) == "" {
		return fmt.Errorf("privacy mechanism cannot be empty")
	}

	var participants []string
	if err := json.Unmarshal([]byte(participantsJSON), &participants); err != nil {
		return fmt.Errorf("participants must be a JSON array of MSP IDs: %w", err)
	}
	if len(participants) == 0 {
		return fmt.Errorf("at least one participant is required")
	}

	seen := make(map[string]bool)
	callerIncluded := false
	for _, participant := range participants {
		if seen[participant] {
			return fmt.Errorf("duplicate participant: %s", participant)
		}
		seen[participant] = true

		if strings.TrimSpace(participant) == "" {
			return fmt.Errorf("participant MSP ID cannot be empty")
		}
		if err := validateRegisteredHospitalRecord(ctx, participant); err != nil {
			return fmt.Errorf("invalid participant %s: %w", participant, err)
		}
		if participant == msp {
			callerIncluded = true
		}
	}
	if !callerIncluded {
		return fmt.Errorf("submitting organization must be included in participants")
	}

	key := "ROUND_" + roundID
	existing, err := ctx.GetStub().GetState(key)
	if err != nil {
		return err
	}
	if existing != nil {
		return fmt.Errorf("training round %s already exists", roundID)
	}

	txID, timestamp, err := transactionMetadata(ctx)
	if err != nil {
		return err
	}

	record := TrainingRound{
		DocType:      "trainingRound",
		RoundID:      roundID,
		Participants: participants,
		Epsilon:      epsilon,
		Delta:        delta,
		Mechanism:    mechanism,
		Status:       "RECORDED",
		SubmittedBy:  msp,
		TxID:         txID,
		Timestamp:    timestamp,
	}
	data, err := json.Marshal(record)
	if err != nil {
		return err
	}
	return ctx.GetStub().PutState(key, data)
}

// RegisterModel records a model version and its SHA-256 artifact digest.
func (s *SmartContract) RegisterModel(
	ctx contractapi.TransactionContextInterface,
	modelID string,
	version string,
	artifactHash string,
	roundID string,
	epsilon float64,
	delta float64,
) error {
	msp, err := requireRegisteredHospital(ctx)
	if err != nil {
		return err
	}

	if strings.TrimSpace(modelID) == "" || strings.TrimSpace(version) == "" {
		return fmt.Errorf("model ID and version are required")
	}

	if !validateHash(artifactHash) {
		return fmt.Errorf("artifact hash must be a 64-character hexadecimal SHA-256 digest")
	}

	if math.IsNaN(epsilon) || math.IsInf(epsilon, 0) ||
		math.IsNaN(delta) || math.IsInf(delta, 0) ||
		epsilon <= 0 || delta <= 0 || delta >= 1 {
		return fmt.Errorf("invalid differential privacy parameters")
	}

	if strings.TrimSpace(roundID) == "" {
		return fmt.Errorf("round ID cannot be empty")
	}

	roundData, err := ctx.GetStub().GetState("ROUND_" + roundID)
	if err != nil {
		return err
	}
	if roundData == nil {
		return fmt.Errorf("training round %s does not exist", roundID)
	}

	var trainingRound TrainingRound
	if err := json.Unmarshal(roundData, &trainingRound); err != nil {
		return fmt.Errorf("failed to decode training round: %w", err)
	}

	if trainingRound.DocType != "trainingRound" {
		return fmt.Errorf("invalid training round document type")
	}
	if trainingRound.RoundID != roundID {
		return fmt.Errorf("training round ID does not match ledger key")
	}
	if trainingRound.Status != "RECORDED" {
		return fmt.Errorf("training round is not in RECORDED status")
	}
	if strings.TrimSpace(trainingRound.Mechanism) == "" {
		return fmt.Errorf("training round mechanism cannot be empty")
	}

	if math.IsNaN(trainingRound.Epsilon) || math.IsInf(trainingRound.Epsilon, 0) ||
		math.IsNaN(trainingRound.Delta) || math.IsInf(trainingRound.Delta, 0) ||
		trainingRound.Epsilon <= 0 ||
		trainingRound.Delta <= 0 || trainingRound.Delta >= 1 {
		return fmt.Errorf("training round contains invalid differential privacy parameters")
	}

	if len(trainingRound.Participants) == 0 {
		return fmt.Errorf("training round has no participants")
	}

	seen := make(map[string]bool, len(trainingRound.Participants))
	participantFound := false
	submitterFound := false

	if strings.TrimSpace(trainingRound.SubmittedBy) == "" {
		return fmt.Errorf("training round submitter cannot be empty")
	}

	for _, participant := range trainingRound.Participants {
		if strings.TrimSpace(participant) == "" {
			return fmt.Errorf("training round contains an empty participant MSP ID")
		}
		if seen[participant] {
			return fmt.Errorf("training round contains duplicate participant: %s", participant)
		}
		seen[participant] = true

		if err := validateRegisteredHospitalRecord(ctx, participant); err != nil {
			return fmt.Errorf("invalid training round participant %s: %w", participant, err)
		}

		if participant == msp {
			participantFound = true
		}
		if participant == trainingRound.SubmittedBy {
			submitterFound = true
		}
	}

	if !participantFound {
		return fmt.Errorf(
			"submitting organization %s is not a participant in round %s",
			msp, roundID,
		)
	}

	if !submitterFound {
		return fmt.Errorf("training round submitter is not a participant")
	}

	if err := validateRegisteredHospitalRecord(ctx, trainingRound.SubmittedBy); err != nil {
		return fmt.Errorf("invalid training round submitter: %w", err)
	}

	if epsilon != trainingRound.Epsilon || delta != trainingRound.Delta {
		return fmt.Errorf("model privacy parameters do not match training round parameters")
	}

	key := "MODEL_" + modelID + "_" + version
	existing, err := ctx.GetStub().GetState(key)
	if err != nil {
		return err
	}
	if existing != nil {
		return fmt.Errorf("model version already exists")
	}

	txID, timestamp, err := transactionMetadata(ctx)
	if err != nil {
		return err
	}

	record := Model{
		DocType:      "model",
		ModelID:      modelID,
		Version:      version,
		ArtifactHash: strings.ToLower(artifactHash),
		RoundID:      roundID,
		Epsilon:      epsilon,
		Delta:        delta,
		SubmittedBy:  msp,
		TxID:         txID,
		Timestamp:    timestamp,
	}

	data, err := json.Marshal(record)
	if err != nil {
		return err
	}
	return ctx.GetStub().PutState(key, data)
}

func (s *SmartContract) GetModel(
	ctx contractapi.TransactionContextInterface,
	modelID string,
	version string,
) (*Model, error) {
	key := "MODEL_" + modelID + "_" + version
	data, err := ctx.GetStub().GetState(key)
	if err != nil {
		return nil, err
	}
	if data == nil {
		return nil, fmt.Errorf("model version not found")
	}
	var record Model
	if err := json.Unmarshal(data, &record); err != nil {
		return nil, err
	}
	return &record, nil
}

func (s *SmartContract) VerifyModel(
	ctx contractapi.TransactionContextInterface,
	modelID string,
	version string,
	candidateHash string,
) (bool, error) {
	if !validateHash(candidateHash) {
		return false, fmt.Errorf("candidate hash must be a SHA-256 digest")
	}
	record, err := s.GetModel(ctx, modelID, version)
	if err != nil {
		return false, err
	}
	return record.ArtifactHash == strings.ToLower(candidateHash), nil
}

func (s *SmartContract) GetTrainingRound(
	ctx contractapi.TransactionContextInterface,
	roundID string,
) (*TrainingRound, error) {
	data, err := ctx.GetStub().GetState("ROUND_" + roundID)
	if err != nil {
		return nil, err
	}
	if data == nil {
		return nil, fmt.Errorf("training round not found")
	}
	var record TrainingRound
	if err := json.Unmarshal(data, &record); err != nil {
		return nil, err
	}
	return &record, nil
}

func (s *SmartContract) GetHospital(
	ctx contractapi.TransactionContextInterface,
	hospitalID string,
) (*Hospital, error) {
	data, err := ctx.GetStub().GetState("HOSPITAL_" + hospitalID)
	if err != nil {
		return nil, err
	}
	if data == nil {
		return nil, fmt.Errorf("hospital not found")
	}
	var record Hospital
	if err := json.Unmarshal(data, &record); err != nil {
		return nil, err
	}
	return &record, nil
}

func (s *SmartContract) GetHistory(
	ctx contractapi.TransactionContextInterface,
	key string,
) ([]HistoryEntry, error) {
	if !regexp.MustCompile(`^(HOSPITAL_|ROUND_|MODEL_|MEMBERSHIP_)`).MatchString(key) {
		return nil, fmt.Errorf("unsupported history key")
	}

	iter, err := ctx.GetStub().GetHistoryForKey(key)
	if err != nil {
		return nil, err
	}
	defer iter.Close()

	var result []HistoryEntry
	for iter.HasNext() {
		entry, err := iter.Next()
		if err != nil {
			return nil, err
		}
		value := json.RawMessage(entry.Value)
		result = append(result, HistoryEntry{
			TxID:      entry.TxId,
			Timestamp: entry.Timestamp.AsTime().UTC().Format(time.RFC3339Nano),
			IsDelete:  entry.IsDelete,
			Value:     string(value),
		})
	}
	return result, nil
}

// HashArtifact computes a SHA-256 digest for a supplied byte string.
// For large files, compute SHA-256 in the FL application, not in chaincode.
func (s *SmartContract) ValidateSHA256(
	ctx contractapi.TransactionContextInterface,
	value string,
) (string, error) {
	if value == "" {
		return "", fmt.Errorf("input cannot be empty")
	}
	sum := sha256.Sum256([]byte(value))
	return hex.EncodeToString(sum[:]), nil
}

func main() {
	chaincode, err := contractapi.NewChaincode(&SmartContract{})
	if err != nil {
		panic(fmt.Sprintf("create MediBELL chaincode: %v", err))
	}
	if err := chaincode.Start(); err != nil {
		panic(fmt.Sprintf("start MediBELL chaincode: %v", err))
	}
}
