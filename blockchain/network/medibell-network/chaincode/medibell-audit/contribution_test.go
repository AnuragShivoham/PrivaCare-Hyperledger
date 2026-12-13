package main

import (
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/hyperledger/fabric-chaincode-go/shimtest"
	"github.com/hyperledger/fabric-contract-api-go/contractapi"
)

const (
	testContributionRound = "contribution-test-round"
	testContributionHash  = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
)

func setupContributionTest(
	t *testing.T,
	participants []string,
) (*SmartContract, *shimtest.MockStub) {
	t.Helper()

	contract := &SmartContract{}
	_, stub := newTestContext("HospitalOrg1MSP")

	for _, msp := range []string{
		"HospitalOrg1MSP",
		"HospitalOrg2MSP",
		"HospitalOrg3MSP",
		"HospitalOrg4MSP",
	} {
		seedRegisteredHospital(t, stub, msp)
	}

	participantsJSON, err := json.Marshal(participants)
	if err != nil {
		t.Fatal(err)
	}

	err = runMembershipTx(
		stub,
		"seed-contribution-round",
		"HospitalOrg1MSP",
		nil,
		func(ctx contractapi.TransactionContextInterface) error {
			return contract.CreateTrainingRound(
				ctx,
				testContributionRound,
				string(participantsJSON),
				1.0,
				0.00001,
				"AnalyticGaussian",
			)
		},
	)
	if err != nil {
		t.Fatalf("failed to create test round: %v", err)
	}

	return contract, stub
}

func submitTestContribution(
	t *testing.T,
	contract *SmartContract,
	stub *shimtest.MockStub,
	txID, msp, clientID, hash string,
	epsilon, delta, sigma float64,
) error {
	t.Helper()
	return runMembershipTx(
		stub,
		txID,
		msp,
		nil,
		func(ctx contractapi.TransactionContextInterface) error {
			return contract.SubmitContribution(
				ctx,
				testContributionRound,
				clientID,
				hash,
				epsilon,
				delta,
				sigma,
			)
		},
	)
}

func TestSubmitContributionValid(t *testing.T) {
	contract, stub := setupContributionTest(t, []string{
		"HospitalOrg1MSP",
		"HospitalOrg2MSP",
		"HospitalOrg3MSP",
		"HospitalOrg4MSP",
	})

	err := submitTestContribution(
		t, contract, stub, "contribution-valid-tx",
		"HospitalOrg2MSP", "client_2", testContributionHash,
		1.0, 0.00001, 2.5,
	)
	if err != nil {
		t.Fatalf("valid contribution rejected: %v", err)
	}

	queryCtx := &contractapi.TransactionContext{}
	queryCtx.SetStub(stub)
	queryCtx.SetClientIdentity(&testIdentity{mspID: "HospitalOrg2MSP"})

	got, err := contract.GetContribution(
		queryCtx,
		testContributionRound,
		"client_2",
	)
	if err != nil {
		t.Fatalf("GetContribution failed: %v", err)
	}

	if got.DocType != "dpContribution" ||
		got.ClientID != "client_2" ||
		got.SubmittedByMSP != "HospitalOrg2MSP" ||
		got.SubmittedByID != "x509::test-user" ||
		got.ContributionHash != testContributionHash ||
		got.Epsilon != 1.0 || got.Delta != 0.00001 ||
		got.NoiseSigma != 2.5 ||
		got.TxID != "contribution-valid-tx" ||
		got.Timestamp == "" {
		t.Fatalf("unexpected contribution record: %+v", got)
	}
}

func TestSubmitContributionRejectsWrongMSPMapping(t *testing.T) {
	contract, stub := setupContributionTest(t, []string{
		"HospitalOrg1MSP", "HospitalOrg2MSP",
	})

	err := submitTestContribution(
		t, contract, stub, "wrong-msp-tx",
		"HospitalOrg2MSP", "client_1", testContributionHash,
		1.0, 0.00001, 2.5,
	)
	if err == nil {
		t.Fatal("wrong client/MSP mapping was accepted")
	}
}

func TestSubmitContributionRejectsNonParticipant(t *testing.T) {
	contract, stub := setupContributionTest(t, []string{
		"HospitalOrg1MSP", "HospitalOrg2MSP",
	})

	err := submitTestContribution(
		t, contract, stub, "nonparticipant-tx",
		"HospitalOrg3MSP", "client_3", testContributionHash,
		1.0, 0.00001, 2.5,
	)
	if err == nil {
		t.Fatal("nonparticipant contribution was accepted")
	}
}

func TestSubmitContributionRejectsDuplicate(t *testing.T) {
	contract, stub := setupContributionTest(t, []string{
		"HospitalOrg1MSP",
	})

	submit := func(tx string) error {
		return submitTestContribution(
			t, contract, stub, tx,
			"HospitalOrg1MSP", "client_1", testContributionHash,
			1.0, 0.00001, 2.5,
		)
	}

	if err := submit("first-contribution-tx"); err != nil {
		t.Fatalf("first submission failed: %v", err)
	}
	if err := submit("duplicate-contribution-tx"); err == nil {
		t.Fatal("duplicate contribution was accepted")
	}
}

func TestSubmitContributionRejectsInvalidHash(t *testing.T) {
	contract, stub := setupContributionTest(t, []string{"HospitalOrg1MSP"})

	for _, hash := range []string{
		"",
		"not-a-hash",
		strings.Repeat("z", 64),
		strings.Repeat("a", 63),
	} {
		err := submitTestContribution(
			t, contract, stub, "invalid-hash-tx",
			"HospitalOrg1MSP", "client_1", hash,
			1.0, 0.00001, 2.5,
		)
		if err == nil {
			t.Fatalf("invalid hash accepted: %q", hash)
		}
	}
}

func TestSubmitContributionRejectsInvalidPrivacyParameters(t *testing.T) {
	tests := []struct {
		name                  string
		epsilon, delta, sigma float64
	}{
		{"epsilon mismatch", 2.0, 0.00001, 2.5},
		{"delta mismatch", 1.0, 0.00002, 2.5},
		{"zero sigma", 1.0, 0.00001, 0},
		{"negative sigma", 1.0, 0.00001, -1},
		{"nan sigma", 1.0, 0.00001, math.NaN()},
		{"infinite sigma", 1.0, 0.00001, math.Inf(1)},
		{"invalid epsilon", math.NaN(), 0.00001, 2.5},
		{"invalid delta", 1.0, 1.0, 2.5},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			contract, stub := setupContributionTest(t, []string{"HospitalOrg1MSP"})
			err := submitTestContribution(
				t, contract, stub, "invalid-params-tx",
				"HospitalOrg1MSP", "client_1", testContributionHash,
				tc.epsilon, tc.delta, tc.sigma,
			)
			if err == nil {
				t.Fatal("invalid privacy parameters were accepted")
			}
		})
	}
}

func TestSubmitContributionRejectsUnknownClient(t *testing.T) {
	contract, stub := setupContributionTest(t, []string{"HospitalOrg1MSP"})

	err := runMembershipTx(
		stub, "unknown-client-tx", "HospitalOrg1MSP", nil,
		func(ctx contractapi.TransactionContextInterface) error {
			return contract.SubmitContribution(
				ctx, testContributionRound, "client_5",
				testContributionHash, 1.0, 0.00001, 2.5,
			)
		},
	)
	if err == nil {
		t.Fatal("unknown client ID was accepted")
	}
}

func TestGetContributionNotFound(t *testing.T) {
	contract, _ := setupContributionTest(t, []string{"HospitalOrg1MSP"})
	ctx, _ := newTestContext("HospitalOrg1MSP")

	_, err := contract.GetContribution(ctx, testContributionRound, "client_1")
	if err == nil {
		t.Fatal("missing contribution should return an error")
	}
}

func TestGetContributionReturnsValidRecord(t *testing.T) {
	contract, stub := setupContributionTest(t, []string{
		"HospitalOrg1MSP",
		"HospitalOrg2MSP",
	})

	err := submitTestContribution(
		t, contract, stub, "contribution-read-valid-tx",
		"HospitalOrg2MSP", "client_2", testContributionHash,
		1.0, 0.00001, 2.5,
	)
	if err != nil {
		t.Fatalf("failed to submit test contribution: %v", err)
	}

	// Reuse the ledger stub populated by SubmitContribution.
	ctx := &contractapi.TransactionContext{}
	ctx.SetStub(stub)
	ctx.SetClientIdentity(&testIdentity{mspID: "HospitalOrg2MSP"})

	got, err := contract.GetContribution(
		ctx,
		testContributionRound,
		"client_2",
	)
	if err != nil {
		t.Fatalf("valid contribution retrieval failed: %v", err)
	}

	if got.DocType != "dpContribution" {
		t.Errorf("unexpected document type: %s", got.DocType)
	}
	if got.RoundID != testContributionRound {
		t.Errorf("unexpected round ID: %s", got.RoundID)
	}
	if got.ClientID != "client_2" {
		t.Errorf("unexpected client ID: %s", got.ClientID)
	}
	if got.ContributionHash != testContributionHash {
		t.Errorf("unexpected contribution hash: %s", got.ContributionHash)
	}
	if got.Epsilon != 1.0 || got.Delta != 0.00001 {
		t.Errorf("unexpected privacy parameters: epsilon=%v delta=%v",
			got.Epsilon, got.Delta)
	}
	if got.NoiseSigma != 2.5 {
		t.Errorf("unexpected noise sigma: %v", got.NoiseSigma)
	}
	if got.SubmittedByMSP != "HospitalOrg2MSP" {
		t.Errorf("unexpected submitter MSP: %s", got.SubmittedByMSP)
	}
	if got.SubmittedByID == "" {
		t.Error("expected authenticated submitter identity")
	}
	if got.TxID == "" || got.Timestamp == "" {
		t.Error("expected transaction ID and timestamp")
	}
}

func TestGetContributionRejectsInvalidIdentifiers(t *testing.T) {
	contract, _ := setupContributionTest(t, []string{"HospitalOrg1MSP"})
	ctx, _ := newTestContext("HospitalOrg1MSP")

	_, err := contract.GetContribution(ctx, "", "client_1")
	if err == nil {
		t.Fatal("empty round ID should be rejected")
	}

	_, err = contract.GetContribution(
		ctx,
		testContributionRound,
		"client_5",
	)
	if err == nil {
		t.Fatal("unknown client ID should be rejected")
	}
}

func TestGetContributionRejectsMalformedLedgerRecord(t *testing.T) {
	contract, stub := setupContributionTest(t, []string{"HospitalOrg1MSP"})

	key := contributionStateKey(testContributionRound, "client_1")
	stub.State[key] = []byte("{invalid-json")

	ctx, _ := newTestContext("HospitalOrg1MSP")

	_, err := contract.GetContribution(
		ctx,
		testContributionRound,
		"client_1",
	)
	if err == nil {
		t.Fatal("malformed contribution ledger record should be rejected")
	}
}
