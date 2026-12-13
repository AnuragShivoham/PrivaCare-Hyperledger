package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"strings"

	"github.com/hyperledger/fabric-contract-api-go/contractapi"
)

type Contribution struct {
	DocType          string  `json:"docType"`
	RoundID          string  `json:"roundId"`
	ClientID         string  `json:"clientId"`
	ContributionHash string  `json:"contributionHash"`
	Epsilon          float64 `json:"epsilon"`
	Delta            float64 `json:"delta"`
	NoiseSigma       float64 `json:"noiseSigma"`
	SubmittedByMSP   string  `json:"submittedByMsp"`
	SubmittedByID    string  `json:"submittedById"`
	TxID             string  `json:"txId"`
	Timestamp        string  `json:"timestamp"`
}

func expectedClientMSP(clientID string) (string, error) {
	mapping := map[string]string{
		"client_1": "HospitalOrg1MSP",
		"client_2": "HospitalOrg2MSP",
		"client_3": "HospitalOrg3MSP",
		"client_4": "HospitalOrg4MSP",
	}
	msp, ok := mapping[clientID]
	if !ok {
		return "", fmt.Errorf("unknown client ID: %s", clientID)
	}
	return msp, nil
}

func contributionStateKey(roundID, clientID string) string {
	sum := sha256.Sum256([]byte(roundID + "\x00" + clientID))
	return "CONTRIBUTION_" + hex.EncodeToString(sum[:])
}

// SubmitContribution records a hash commitment and authenticated Fabric
// identity metadata. It deliberately does not store contribution statistics.
func (s *SmartContract) SubmitContribution(
	ctx contractapi.TransactionContextInterface,
	roundID string,
	clientID string,
	contributionHash string,
	epsilon float64,
	delta float64,
	noiseSigma float64,
) error {
	if strings.TrimSpace(roundID) == "" {
		return fmt.Errorf("round ID cannot be empty")
	}

	expectedMSP, err := expectedClientMSP(clientID)
	if err != nil {
		return err
	}

	msp, err := requireRegisteredHospital(ctx)
	if err != nil {
		return err
	}
	if msp != expectedMSP {
		return fmt.Errorf(
			"client %s must submit through %s; authenticated MSP is %s",
			clientID, expectedMSP, msp,
		)
	}

	if !validateHash(contributionHash) {
		return fmt.Errorf("contribution hash must be a 64-character hexadecimal SHA-256 digest")
	}

	if math.IsNaN(epsilon) || math.IsInf(epsilon, 0) || epsilon <= 0 ||
		math.IsNaN(delta) || math.IsInf(delta, 0) || delta <= 0 || delta >= 1 ||
		math.IsNaN(noiseSigma) || math.IsInf(noiseSigma, 0) || noiseSigma <= 0 {
		return fmt.Errorf("invalid differential privacy parameters")
	}

	key := contributionStateKey(roundID, clientID)
	existing, err := ctx.GetStub().GetState(key)
	if err != nil {
		return err
	}
	if existing != nil {
		return fmt.Errorf("contribution already submitted for round %s and client %s", roundID, clientID)
	}

	roundData, err := ctx.GetStub().GetState("ROUND_" + roundID)
	if err != nil {
		return err
	}
	if roundData == nil {
		return fmt.Errorf("training round %s does not exist", roundID)
	}

	var round TrainingRound
	if err := json.Unmarshal(roundData, &round); err != nil {
		return fmt.Errorf("failed to decode training round: %w", err)
	}
	if round.DocType != "trainingRound" || round.RoundID != roundID {
		return fmt.Errorf("invalid training round record")
	}
	if round.Status != "RECORDED" {
		return fmt.Errorf("training round is not in RECORDED status")
	}
	if math.IsNaN(round.Epsilon) || math.IsInf(round.Epsilon, 0) ||
		math.IsNaN(round.Delta) || math.IsInf(round.Delta, 0) ||
		round.Epsilon <= 0 || round.Delta <= 0 || round.Delta >= 1 {
		return fmt.Errorf("training round contains invalid privacy parameters")
	}
	if epsilon != round.Epsilon || delta != round.Delta {
		return fmt.Errorf("contribution privacy parameters do not match training round")
	}

	participantFound := false
	for _, participant := range round.Participants {
		if participant == msp {
			participantFound = true
			break
		}
	}
	if !participantFound {
		return fmt.Errorf("authenticated MSP %s is not a participant in round %s", msp, roundID)
	}

	identityID, err := ctx.GetClientIdentity().GetID()
	if err != nil {
		return fmt.Errorf("failed to obtain authenticated client identity: %w", err)
	}
	if strings.TrimSpace(identityID) == "" {
		return fmt.Errorf("authenticated client identity is empty")
	}

	txID, timestamp, err := transactionMetadata(ctx)
	if err != nil {
		return err
	}

	record := Contribution{
		DocType:          "dpContribution",
		RoundID:          roundID,
		ClientID:         clientID,
		ContributionHash: strings.ToLower(contributionHash),
		Epsilon:          epsilon,
		Delta:            delta,
		NoiseSigma:       noiseSigma,
		SubmittedByMSP:   msp,
		SubmittedByID:    identityID,
		TxID:             txID,
		Timestamp:        timestamp,
	}

	data, err := json.Marshal(record)
	if err != nil {
		return err
	}
	return ctx.GetStub().PutState(key, data)
}

// GetContribution retrieves contribution provenance metadata.
func (s *SmartContract) GetContribution(
	ctx contractapi.TransactionContextInterface,
	roundID string,
	clientID string,
) (Contribution, error) {
	if strings.TrimSpace(roundID) == "" {
		return Contribution{}, fmt.Errorf("round ID cannot be empty")
	}
	if _, err := expectedClientMSP(clientID); err != nil {
		return Contribution{}, err
	}

	data, err := ctx.GetStub().GetState(contributionStateKey(roundID, clientID))
	if err != nil {
		return Contribution{}, err
	}
	if data == nil {
		return Contribution{}, fmt.Errorf("contribution not found")
	}

	var record Contribution
	if err := json.Unmarshal(data, &record); err != nil {
		return Contribution{}, fmt.Errorf("failed to decode contribution: %w", err)
	}
	return record, nil
}
