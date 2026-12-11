package net.preibisch.bigstitcher.spark;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Random;
import java.util.stream.Collectors;

import org.junit.jupiter.api.Test;

import mpicbg.spim.data.sequence.ViewId;
import net.preibisch.legacy.mpicbg.PointMatchGeneric;
import net.preibisch.mvrecon.fiji.spimdata.interestpoints.InterestPoint;
import net.preibisch.mvrecon.process.interestpointregistration.pairwise.MatcherPairwiseTools.MatchingTask;
import scala.Tuple3;

/**
 * Match appends each pair's correspondences to both views' lists in the order it gathers its results, and that order
 * is the order each view's correspondences are written in, and the order its idMap numbers the view's partners in.
 * Spark's collect returns the results in an order set by how the pairs were dealt out to its partitions, which follows
 * the session's cores, and a shuffle reads its inputs as they arrive. One page matched at 16 and at 8 workers found the
 * same matches and wrote them in a different order (e11bio's preprocessing pipeline, pp-i51n4.1). Gathered, the
 * results must come out in one order, the canonical pair order the Solver also uses, however they were collected.
 */
public class TestMatchResultOrder
{
	/** Each result carries its own index as its consensus-set ids, so a key names the result as well as its pair. */
	private static List< Tuple3< ArrayList< PointMatchGeneric< InterestPoint > >, ArrayList< Integer >, MatchingTask< ViewId > > > results()
	{
		final String[][] labelPairs = { { "beads", "beads" }, { "beads", "nuclei" }, { "nuclei", "nuclei" } };
		final var results = new ArrayList< Tuple3< ArrayList< PointMatchGeneric< InterestPoint > >, ArrayList< Integer >, MatchingTask< ViewId > > >();

		// two timepoints of a 3 x 4 grid of setups; each tile is paired with its right neighbour, and its lower
		// neighbour is paired with it, so the pairs come in both orientations
		for ( int t = 0; t < 2; ++t )
			for ( int s = 0; s < 12; ++s )
				for ( final String[] labels : labelPairs )
				{
					if ( s % 4 < 3 )
						results.add( result( results.size(), new ViewId( t, s ), new ViewId( t, s + 1 ), labels ) );
					if ( s < 8 )
						results.add( result( results.size(), new ViewId( t, s + 4 ), new ViewId( t, s ), labels ) );
				}

		return results;
	}

	private static Tuple3< ArrayList< PointMatchGeneric< InterestPoint > >, ArrayList< Integer >, MatchingTask< ViewId > > result(
			final int index, final ViewId vA, final ViewId vB, final String[] labels )
	{
		final ArrayList< Integer > ids = new ArrayList<>();
		ids.add( index );
		return new Tuple3<>( new ArrayList<>(), ids, new MatchingTask<>( vA, vB, labels[ 0 ], labels[ 1 ] ) );
	}

	/** The results dealt out to {@code partitions} lists in a seeded random order and uneven shares, as a collect returns them. */
	private static < T > List< ArrayList< T > > collected( final List< T > results, final int partitions, final long seed )
	{
		final Random random = new Random( seed );
		final List< T > shuffled = new ArrayList<>( results );
		Collections.shuffle( shuffled, random );

		final List< ArrayList< T > > out = new ArrayList<>();
		for ( int p = 0; p < partitions; ++p )
			out.add( new ArrayList<>() );
		for ( final T result : shuffled )
			out.get( random.nextInt( partitions ) ).add( result );

		return out;
	}

	private static String key( final Tuple3< ?, ArrayList< Integer >, MatchingTask< ViewId > > result )
	{
		final MatchingTask< ViewId > task = result._3();
		return task.vA.getTimePointId() + "/" + task.vA.getViewSetupId() + " " + task.vB.getTimePointId() + "/"
				+ task.vB.getViewSetupId() + " " + task.labelA + " " + task.labelB + " #" + result._2().get( 0 );
	}

	private static List< String > keys( final List< ? extends Tuple3< ?, ArrayList< Integer >, MatchingTask< ViewId > > > results )
	{
		return results.stream().map( TestMatchResultOrder::key ).collect( Collectors.toList() );
	}

	@Test
	public void theGatheredOrderDoesNotDependOnTheCollect()
	{
		final var results = results();
		final List< String > first = keys( SparkGeometricDescriptorMatching.inPairOrder( collected( results, 1, 1 ) ) );

		for ( final int partitions : new int[] { 1, 2, 3, 7, 16, 128, 342 } )
			for ( long seed = 1; seed <= 8; ++seed )
				assertEquals(
						first,
						keys( SparkGeometricDescriptorMatching.inPairOrder( collected( results, partitions, seed ) ) ),
						"the gathered order depends on how the results were collected (" + partitions + " partitions, seed " + seed + ")" );
	}

	@Test
	public void theResultsAreGatheredInTheCanonicalPairOrder()
	{
		final var results = results();
		final var sorted = new ArrayList<>( results );
		sorted.sort(
				Comparator.comparing( ( Tuple3< ArrayList< PointMatchGeneric< InterestPoint > >, ArrayList< Integer >, MatchingTask< ViewId > > r ) -> r._3().vA )
						.thenComparing( r -> r._3().vB )
						.thenComparing( r -> r._3().labelA )
						.thenComparing( r -> r._3().labelB ) );

		assertEquals(
				keys( sorted ),
				keys( SparkGeometricDescriptorMatching.inPairOrder( collected( results, 16, 3 ) ) ),
				"the results are not gathered in the canonical pair order (view A, view B, label A, label B)" );
	}

	@Test
	public void everyResultIsGatheredOnce()
	{
		final var results = results();
		final List< String > expected = keys( results );
		Collections.sort( expected );

		final List< String > gathered = keys( SparkGeometricDescriptorMatching.inPairOrder( collected( results, 7, 5 ) ) );
		Collections.sort( gathered );

		assertEquals( expected, gathered, "a result was lost or gathered twice" );
	}
}
